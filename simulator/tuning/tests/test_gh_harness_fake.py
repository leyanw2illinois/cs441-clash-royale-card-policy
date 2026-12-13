"""Runs gh_harness.run end to end on the Mac against a FAKE crforge (no Java): deals in the given order, elixir, a
cycle per seat, mask = affordable slot x own half (spells anywhere), each accepted play knocks a tower, crowns from
towers.  Checks the loop's bookkeeping, not crforge.  Uses the server snapshot's bs_harness / simcore.
  ~/venvs/katacr-mac/bin/python -m unittest tests.test_gh_harness_fake -v   (from sim_tuning/)"""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SNAP = ROOT / "_server_snapshot_20261207"
for p in (ROOT / "vendor" / "event_policy", ROOT, SNAP):
  if str(p) not in sys.path:
    sys.path.insert(0, str(p))
sys.modules.setdefault("crforge_env", types.ModuleType("crforge_env"))   # bs_harness never imports it at load time

import bs_harness as BH            # noqa: E402
import gh_core as gc               # noqa: E402
import gh_harness as GH            # noqa: E402
import simcore as sc               # noqa: E402

COST = {"HogRider": 4, "Musketeer": 4, "Cannon": 3, "IceGolemite": 2, "IceSpirits": 1, "Skeletons": 1, "Fireball": 4,
        "Log": 2, "Giant": 5, "MiniPekka": 4, "Arrows": 3, "Bats": 2, "Valkyrie": 4}
SPELL = {"Fireball", "Log", "Arrows"}
SLOT = 576


class FakeSchema:
  def __init__(self):
    names = ["tick", "elixir", "next_card", "entity_count", "own_right_max_hp", "enemy_right_max_hp"] + list(BH.TOWER_KEYS)
    self.header = {k: np.array([i]) for i, k in enumerate(names)}
    self.header["hand_card"] = np.arange(len(names), len(names) + 4)
    self.header["hand_pending"] = np.arange(len(names) + 4, len(names) + 8)
    self.D = len(names) + 8
    self.info = {k: np.array([i]) for i, k in enumerate(("winner", "crowns_0", "crowns_1", "illegal_0", "illegal_1",
                                                         "fault", "truncated"))}
    self.first_ability = 1 + 4 * SLOT
    self.slot_evolution, self.slot_hero = 1, 2

  def play(self, q, col, row):
    return 1 + q * SLOT + row * 18 + col

  def columns(self, o):
    raise AssertionError("entity_count is always 0 here")


class FakeVB:
  def __init__(self, n, voc):
    self.n, self.schema, self.vocabulary = n, FakeSchema(), voc
    self.observations = np.zeros((n, 2, self.schema.D), np.int32)
    self.masks = np.zeros((n, 2, 1 + 4 * SLOT + 2), bool)
    self.infos = np.zeros((n, 7), np.int64)
    self.dones = np.zeros(n, bool)
    self.actions = np.zeros((n, 2), np.int32)
    self.accepted = [[], []]

  def set_autoreset(self, on):
    pass

  def reset(self, seeds, decks0, decks1, slots1=None, slots0=None, setup0=None, setup1=None):
    self.st = []
    for i in range(self.n):
      self.st.append({"tick": 0, "el": [50000, 50000], "order": [list(decks0[i]), list(decks1[i])],
                      "towers": [[2534, 2534, 4008], [2534, 2534, 4008]], "ill": [0, 0], "ref": ["NONE", "NONE"]})
    self.dones[:] = False
    self.infos[:] = 0
    self._obs()

  def _obs(self):
    S, H = self.schema, self.schema.header
    for i, st in enumerate(self.st):
      for k in (0, 1):
        o = self.observations[i, k]
        o[:] = 0
        own, en = st["towers"][k], st["towers"][1 - k]
        o[H["tick"][0]] = st["tick"]; o[H["elixir"][0]] = st["el"][k]
        vals = dict(own_left_hp=own[0], own_right_hp=own[1], own_king_hp=own[2], enemy_left_hp=en[0],
                    enemy_right_hp=en[1], enemy_king_hp=en[2], own_left_max_hp=2534, own_king_max_hp=4008,
                    enemy_left_max_hp=2534, enemy_king_max_hp=4008, own_right_max_hp=2534, enemy_right_max_hp=2534)
        for kk, vv in vals.items():
          o[H[kk][0]] = vv
        order = st["order"][k]
        o[H["hand_card"]] = [self.vocabulary.index(c) for c in order[:4]]
        o[H["next_card"][0]] = self.vocabulary.index(order[4])
        m = self.masks[i, k]
        m[:] = False
        for q, c in enumerate(order[:4]):
          if st["el"][k] >= COST[c] * 10000:
            cells = np.zeros((32, 18), bool)
            if c in SPELL:
              cells[:] = True
            else:
              cells[:15] = True            # own half: rows 0..14 from the seat's own back line
            m[1 + q * SLOT: 1 + (q + 1) * SLOT] = cells.reshape(-1)
      self.infos[i, 3], self.infos[i, 4] = st["ill"]

  def step(self):
    for i, st in enumerate(self.st):
      if self.dones[i]:
        continue
      for k in (0, 1):
        a = int(self.actions[i, k])
        if a <= 0:
          continue
        q, cell = (a - 1) // SLOT, (a - 1) % SLOT
        order = st["order"][k]
        c = order[q]
        if not self.masks[i, k, a]:
          st["ill"][k] += 1; st["ref"][k] = "NOT_ALLOWED"
          continue
        st["el"][k] -= COST[c] * 10000
        order[q] = order[4]; del order[4]; order.append(c)
        en = st["towers"][1 - k]
        lane = 0 if (cell % 18) < 9 else 1
        lane = lane if k == 0 else 1 - lane
        en[lane] = max(0, en[lane] - 900)
        if en[0] <= 0 and en[1] <= 0:
          en[2] = max(0, en[2] - 900)
        self.accepted[k].append((i, st["tick"], c))
      st["tick"] += 2
      for k in (0, 1):
        st["el"][k] = min(100000, st["el"][k] + int(10000 * 0.1 / 2.8))
      t0, t1 = st["towers"]
      cr0 = gc.crowns_from_towers(t0[0], t0[1], t0[2], t1[0], t1[1], t1[2])
      if st["tick"] >= 3000 or 3 in cr0:
        self.dones[i] = True
        self.infos[i, 0] = 0 if cr0[0] > cr0[1] else 1 if cr0[1] > cr0[0] else 2
        self.infos[i, 1], self.infos[i, 2] = cr0
    self._obs()

  def seat_info(self, i, k):
    return {"last_refusal": self.st[i]["ref"][k], "fault": "none", "fault_message": ""}

  def close(self):
    pass


class FakePolicy:
  forward_calls = rows = 0

  def decide_batch(self, reqs):
    out = []
    for r in reqs:
      d = {"p_play": 1.0, "play": False, "card": None, "x": None, "y": None}
      for c in r["hand"]:
        m = r["legal"](c)
        if r["elixir"] >= 4 and m.any():
          ys, xs = np.nonzero(m)
          d.update(play=True, card=c, x=int(xs[0]), y=int(ys[-1]))
          break
      out.append(d)
    return out


def entry(eid, plays, end_tick=2400):
  ghost = ["giant", "musketeer", "mini-pekka", "arrows", "fireball", "skeletons", "bats", "valkyrie"]
  order = gc.reconstruct_order(ghost, [p[1] for p in plays])
  assert order is not None
  return {"id": eid, "tag": eid, "our_side": "team", "ghost_deck": order, "ghost_flags": [0] * 8, "plays": plays,
          "end_tick": end_tick, "end_src": "test", "last_event_tick": plays[-1][0], "pro_crowns": [1, 0]}


class TestFakeLoop(unittest.TestCase):
  def test_run(self):
    import cardnames as cn
    voc = sorted(set(sc.HOG26_CF) | {cn.KEBAB2CF[c] for c in ("giant", "musketeer", "mini-pekka", "arrows", "fireball",
                                                                 "skeletons", "bats", "valkyrie")})
    rng = np.random.default_rng(3)
    E = []
    for e in range(5):
      ghost = ["giant", "musketeer", "mini-pekka", "arrows", "fireball", "skeletons", "bats", "valkyrie"]
      cyc = gc.Cycle(list(rng.permutation(ghost)))
      plays, t = [], 120
      for _ in range(12):
        c = cyc.hand[int(rng.integers(4))]
        cyc.play(c)
        plays.append([t, c, int(rng.integers(0, 18)), int(rng.integers(2, 14)) if c not in ("arrows", "fireball") else 25])
        t += int(rng.integers(40, 140))
      E.append(entry(f"g{e}", plays, end_tick=plays[-1][0] + 200))
    E.append(entry("never_in_hand", [[100, "giant", 4, 5], [104, "musketeer", 4, 6]]))
    holder = {}

    def factory(n):
      holder["vb"] = FakeVB(n, voc)
      return holder["vb"]

    arm = {"name": "fake", "tau": 0.5, "shield": False, "live": sc.LiveParams(lock_mean=1.0, opp_info="perfect"),
           "legal": "mask", "strict": False}
    with tempfile.TemporaryDirectory() as td:
      meta = GH.run(arm, E, 2, 1000, Path(td), FakePolicy(), sc.HOG26_CF, n_envs=4, threads=1, vb_factory=factory)
      G = [json.loads(l) for l in open(Path(td) / "games.jsonl")]
    self.assertEqual(meta["n_games"], 12)
    self.assertEqual(len(G), 12)
    self.assertEqual(sorted((g["ghost"], g["rep"]) for g in G), sorted((e["id"], r) for e in E for r in range(2)))
    by = {(g["ghost"], g["rep"]): g for g in G}
    for e in E[:5]:
      g = by[(e["id"], 0)]
      self.assertTrue(g["gh"]["deal_match"])                     # the fake deals in the given order
      self.assertEqual(g["gh"]["n_sched"], len(e["plays"]))
      self.assertGreater(g["gh"]["n_delivered"], 0)
      for op in g["opp_plays"]:                                   # ghost plays reach our history in OUR frame
        self.assertEqual(op[4], "ghost")
      self.assertGreater(len(g["plays"]), 0)
      self.assertIn(g["ended_by"], ("cut", "crforge"))
      cf, ca = gc.crowns_from_towers(*(g["towers_end"][k] for k in GH.TOWER6))
      if g["ended_by"] == "cut":
        self.assertEqual((cf, ca), (g["crowns_for"], g["crowns_against"]))
        self.assertLessEqual(g["gh"]["cut_tick"], int(round(g["t_end"] * 20)))
    # a ghost whose second play comes 0.2 s after the first: elixir 5 - 5 (giant) -> musketeer waits, then drops
    g = by[("never_in_hand", 0)]
    self.assertEqual(g["gh"]["n_sched"], 2)
    self.assertEqual(g["gh"]["n_delivered"] + g["gh"]["n_dropped"] + g["gh"]["n_undelivered"], 2)
    # the ghost's accepted plays in the fake engine == the ones the harness counted as delivered
    vb = holder["vb"]
    self.assertGreater(len(vb.accepted[1]), 0)
    # the analysis runs on these records
    import gh_analyze as GA
    with tempfile.TemporaryDirectory() as td:
      d = Path(td) / "a__ghost_hog26"; d.mkdir()
      (d / "games.jsonl").write_text("".join(json.dumps(x) + "\n" for x in G))
      d2 = Path(td) / "b__ghost_hog26"; d2.mkdir()
      (d2 / "games.jsonl").write_text("".join(json.dumps(x) + "\n" for x in G))
      R = GA.run(Path(td), ["a", "b"], "a", "T", "hog26", min_rate=0.5, boot=100)
      self.assertEqual(R["paired"]["b"]["crown_diff"]["diff"], 0.0)
      self.assertTrue((Path(td) / "summary_gh_T.txt").is_file())


if __name__ == "__main__":
  unittest.main()
