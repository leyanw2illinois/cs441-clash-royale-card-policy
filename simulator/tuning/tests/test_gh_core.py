"""Mac unit tests for gh_core (pure pieces of the ghost evaluation).
  ~/venvs/katacr-mac/bin/python -m unittest tests.test_gh_core -v   (from sim_tuning/)"""
import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor" / "event_policy"))
import gh_core as gc                       # noqa: E402
import simcore as sc                       # noqa: E402
from data import side_view, HOG26          # noqa: E402

GHOST = ["giant", "musketeer", "mini-pekka", "arrows", "fireball", "skeletons", "bats", "valkyrie"]


def payload(team_deck, opp_deck, plays, abilities=(), extra_battle=None):
  """plays: (tick, side, card, x, y) in replay millitile coords."""
  ev = [{"kind": "play_card", "side": s, "card_key": c, "source_index": i,
         "source_fields": {"data_t": t, "data_x": x, "data_y": y}} for i, (t, s, c, x, y) in enumerate(plays)]
  ev += [{"kind": "ability", "side": s, "card_key": c, "source_index": 999,
          "source_fields": {"data_t": t}} for (t, s, c) in abilities]
  b = {"team": {"crowns": 1, "players": [{"deck": [{"card_key": c} for c in team_deck]}]},
       "opponent": {"crowns": 0, "players": [{"deck": [{"card_key": c} for c in opp_deck]}]},
       "result": "win", "battle_type": "PvP"}
  b.update(extra_battle or {})
  return {"battle": b, "events": ev}


class TestCycle(unittest.TestCase):
  def test_cycle_rule(self):
    c = gc.Cycle(list("abcdefgh"))
    self.assertTrue(c.play("b"))
    self.assertEqual(c.hand, list("aecd"))
    self.assertEqual(c.queue, list("fghb"))
    self.assertFalse(c.play("b"))         # b is at the back of the queue now

  def test_reconstruct_finds_true_order(self):
    rng = np.random.default_rng(0)
    for trial in range(30):
      order = list(rng.permutation(GHOST))
      cyc = gc.Cycle(order)
      plays = []
      for _ in range(25):
        c = cyc.hand[int(rng.integers(4))]
        plays.append(c); cyc.play(c)
      got = gc.reconstruct_order(GHOST, plays)
      self.assertIsNotNone(got)
      cyc2 = gc.Cycle(got)
      self.assertTrue(all(cyc2.play(p) for p in plays))

  def test_reconstruct_rejects(self):
    self.assertIsNone(gc.reconstruct_order(GHOST, ["hog-rider"]))
    # the same card twice in a row is impossible (it goes to the back of a 4-card queue)
    self.assertIsNone(gc.reconstruct_order(GHOST, ["giant", "giant"]))


class TestFrames(unittest.TestCase):
  def test_cell_to_opp_tile_inverts_simcore(self):
    for x, y in itertools.product(range(18), range(32)):
      c1, r1 = gc.cell_to_opp_tile(x, y)
      self.assertEqual(sc.opp_tile_to_cell(c1, r1), (x, y))

  def test_entries_frame_and_side(self):
    # team = Hog 2.6 at LOW replay y (so side_view flips); opponent plays on its own (high-y) half
    plays = [(100, "team", "hog-rider", 4500, 15000), (110, "team", "ice-golem", 4500, 9000),
             (120, "team", "cannon", 9000, 10000), (130, "opponent", "giant", 3500, 24000),
             (150, "opponent", "musketeer", 3500, 29000), (170, "opponent", "arrows", 4500, 6000)]
    p = payload(HOG26, GHOST, plays)
    b, why = gc.payload_to_battle("T1", p)
    self.assertEqual(why, "ok")
    st = {}
    E = gc.make_entries(b, HOG26, side_view, supported=None, stats=st)
    self.assertEqual(len(E), 1, st)
    e = E[0]
    self.assertEqual(e["our_side"], "team")
    # opponent giant at replay (3.5, 24) -> our frame after the flip: x = 17 - 3 = 14, y = 31 - 24 = 7 (their half)
    self.assertEqual(e["plays"][0], [130, "giant", 14, 7])
    hits, tot = gc.own_half_share(e, {"arrows"})
    self.assertEqual((hits, tot), (2, 2))
    # the order works for the recorded plays
    cyc = gc.Cycle(e["ghost_deck"])
    self.assertTrue(all(cyc.play(q[1]) for q in e["plays"]))

  def test_entries_filters(self):
    plays = [(100, "team", "hog-rider", 4500, 15000), (110, "team", "ice-golem", 4500, 9000),
             (120, "team", "cannon", 9000, 10000), (130, "opponent", "giant", 3500, 24000)]
    b, _ = gc.payload_to_battle("T2", payload(HOG26, GHOST, plays, abilities=[(200, "opponent", "giant")]))
    st = {}
    self.assertEqual(gc.make_entries(b, HOG26, side_view, stats=st), [])
    self.assertEqual(st.get("skip_ability_used"), 1)
    b, _ = gc.payload_to_battle("T3", payload(HOG26, GHOST, plays))
    st = {}
    self.assertEqual(gc.make_entries(b, HOG26, side_view, supported=set(GHOST) - {"bats"}, stats=st), [])
    self.assertEqual(st.get("skip_unsupported_card"), 1)
    hero = [c if c != "giant" else "giant-hero" for c in GHOST]
    b, _ = gc.payload_to_battle("T4", payload(HOG26, hero, plays))
    self.assertEqual(len(gc.make_entries(b, HOG26, side_view, hero_policy="skip_if_used")), 1)
    self.assertEqual(gc.make_entries(b, HOG26, side_view, hero_policy="skip_deck"), [])
    e = gc.make_entries(b, HOG26, side_view)[0]
    self.assertEqual(e["ghost_flags"][e["ghost_deck"].index("giant")], 2)

  def test_end_tick(self):
    plays = [(100, "team", "hog-rider", 4500, 15000), (110, "team", "ice-golem", 4500, 9000),
             (120, "team", "cannon", 9000, 10000), (130, "opponent", "giant", 3500, 24000)]
    b, _ = gc.payload_to_battle("T5", payload(HOG26, GHOST, plays, extra_battle={"duration_s": 181}))
    self.assertEqual((b["end_tick"], b["end_src"]), (3620, "duration_s"))
    e = gc.make_entries(b, HOG26, side_view)[0]
    self.assertEqual(gc.cut_tick(e, "replay_end"), (3620, "replay:duration_s"))
    b, _ = gc.payload_to_battle("T6", payload(HOG26, GHOST, plays))
    e = gc.make_entries(b, HOG26, side_view)[0]
    self.assertEqual(gc.cut_tick(e, "replay_end", pad_ticks=60), (190, "last_event+pad"))


class TestScript(unittest.TestCase):
  def test_due_retry_drop(self):
    g = gc.GhostScript([[100, "giant", 5, 5], [130, "arrows", 6, 6], [500, "bats", 1, 1]], cut=400, slack=40)
    self.assertEqual(len(g.plays), 2)                 # the play after the cut is not scheduled
    g.advance(99); self.assertEqual(g.pending, [])
    g.advance(100); self.assertEqual(g.pending, [0])
    hand = ["arrows", None, "bats", "skeletons"]
    self.assertIsNone(g.choose(hand, lambda q, x, y: True))
    self.assertEqual(g.why[0], "not_in_hand")
    g.advance(130)
    ch = g.choose(hand, lambda q, x, y: True)       # the younger play goes when the older one cannot
    self.assertEqual(ch[:4], (1, 0, 6, 6))
    g.submitted(1, False); g.answer(132, True)
    self.assertEqual(g.status[1], "delivered"); self.assertEqual(g.delay[1], 2)
    g.advance(141)
    self.assertEqual(g.status[0], "dropped")
    f = g.finish()
    self.assertEqual((f["n_sched"], f["n_delivered"], f["n_dropped"], f["rate"]), (2, 1, 1, 0.5))
    self.assertEqual(f["drop_reasons"], {"not_in_hand": 1})

  def test_refused_then_retry_and_in_flight_not_dropped(self):
    g = gc.GhostScript([[100, "giant", 5, 5]], cut=999, slack=2)
    g.advance(100)
    ch = g.choose(["giant"], lambda q, x, y: True)
    g.submitted(ch[0], False)
    g.advance(110)                                    # in flight: not dropped even past the slack
    self.assertEqual(g.pending, [0])
    g.answer(110, False)
    self.assertEqual(g.why[0], "refused")
    g.advance(111)
    self.assertEqual(g.status[0], "dropped")
    self.assertEqual(g.finish()["drop_reasons"], {"refused": 1})

  def test_slot_closed_and_snap(self):
    g = gc.GhostScript([[10, "giant", 5, 5]], cut=999)
    g.advance(10)
    self.assertIsNone(g.choose(["giant"], lambda q, x, y: True, slot_open=lambda q: False))
    self.assertEqual(g.why[0], "slot_closed")
    ok = lambda q, x, y: (x, y) == (5, 6)
    self.assertEqual(g.choose(["giant"], ok, snap_radius=1), (0, 0, 5, 6, True))
    self.assertIsNone(g.choose(["giant"], ok, snap_radius=0))
    self.assertEqual(g.why[0], "cell_closed")
    other_lane = lambda q, x, y: (x, y) == (9, 5)    # x 8 -> 9 crosses the lane line: never snapped there
    g2 = gc.GhostScript([[10, "giant", 8, 5]], cut=999); g2.advance(10)
    self.assertIsNone(g2.choose(["giant"], other_lane, snap_radius=1))


class TestScoring(unittest.TestCase):
  def test_crowns(self):
    self.assertEqual(gc.crowns_from_towers(100, 0, 100, 0, 0, 50), (2, 1))
    self.assertEqual(gc.crowns_from_towers(100, 100, 0, 0, 100, 100), (1, 3))
    self.assertEqual(gc.winner_of(1, 1), 2)
    self.assertEqual(gc.winner_of(2, 1), 0)
    self.assertEqual(gc.crowns_after_script([100, 900], 800), 1)
    self.assertEqual(gc.crowns_after_script([100, 830], 800), 0)

  def test_holdout(self):
    import zlib
    self.assertEqual(gc.holdout_hash("abc"), zlib.crc32(b"abc") & 0x7FFFFFFF)
    share = np.mean([gc.in_holdout(f"tag{i}") for i in range(20000)])
    self.assertAlmostEqual(share, 0.02, delta=0.004)

  def test_cluster_boot(self):
    a = {("g%d" % i, r): 0.0 for i in range(40) for r in range(2)}
    b = {k: 1.0 for k in a}
    d = gc.cluster_boot_paired(a, b, 200)
    self.assertEqual((d["n"], d["n_ghosts"], d["diff"], d["ci95"]), (80, 40, 1.0, [1.0, 1.0]))
    rng = np.random.default_rng(1)
    b = {k: float(rng.normal()) for k in a}
    d = gc.cluster_boot_paired(a, b, 500)
    self.assertLess(d["ci95"][0], d["diff"]); self.assertGreater(d["ci95"][1], d["diff"])


if __name__ == "__main__":
  unittest.main()
