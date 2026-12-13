"""Left/right + frame verification in crforge (asymmetric tests), the batched-policy check, and an entity-name probe.
  python verify_frame.py            (evt python; writes out/verify_frame.json)"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness                                                             # noqa: E402  (sets up paths)
import numpy as np                                                         # noqa: E402
import simcore as sc                                                       # noqa: E402
from crforge_env import LadderConfig, VectorBattle                         # noqa: E402

DECK0 = ["HogRider", "Knight", "Archer", "Musketeer", "Skeletons", "IceSpirits", "Fireball", "Log"]
DECK1 = ["Giant", "Knight", "Archer", "Musketeer", "Skeletons", "IceSpirits", "Fireball", "Log"]


def hdr(s, o, k):
  return int(o[int(np.ravel(s.header[k])[0])])


def find_seed(v, s, card0, card1):
  for seed in range(1, 400):
    v.reset([seed], DECK0, DECK1)
    h0 = [v.vocabulary[int(c)] for c in np.ravel(s.field(v.observations[0, 0], "hand_card"))]
    h1 = [v.vocabulary[int(c)] for c in np.ravel(s.field(v.observations[0, 1], "hand_card"))]
    if card0 in h0 and card1 in h1:
      return seed, h0.index(card0), h1.index(card1)
  raise RuntimeError("no seed")


def run_case(v, s, who, cell):
  """who 0: our HogRider at our cell; who 1: their Giant at the cell (our frame) -> tile in their frame."""
  seed, k0, k1 = find_seed(v, s, "HogRider", "Giant")
  v.reset([seed], DECK0, DECK1)
  if who == 0:
    col, row = sc.cell_to_own_tile(*cell); a = (s.play(k0, col, row), 0)
  else:
    col, row = sc.cell_to_opp_tile(*cell); a = (0, s.play(k1, col, row))
  out = {"who": who, "cell": cell, "tile": [col, row], "first_seen_cont": None}
  name = "HogRider" if who == 0 else "Giant"
  start = {k: hdr(s, v.observations[0, 0], k) for k in ("own_left_hp", "own_right_hp", "enemy_left_hp", "enemy_right_hp")}
  given = False
  for step in range(900):
    seat = 0 if who == 0 else 1
    k = k0 if who == 0 else k1
    seg = v.masks[0, seat, 1 + k * 576: 1 + (k + 1) * 576]
    if not given and seg.any():                      # the start cooldown keeps every play closed for ~4.5 s
      idx = np.flatnonzero(seg); rr, cc = idx // 18, idx % 18
      j = int(np.argmin((rr - row) ** 2 + (cc - col) ** 2))
      act = 1 + k * 576 + int(idx[j])
      v.actions[0] = (act, 0) if seat == 0 else (0, act)
      given = True; out["given_tick"] = hdr(s, v.observations[0, 0], "tick"); out["tile_given"] = [int(cc[j]), int(rr[j])]
    else:
      v.actions[0] = (0, 0)
    v.step()
    o = v.observations[0, 0]
    n = hdr(s, o, "entity_count"); c = s.columns(o)
    if out["first_seen_cont"] is None:
      for j in range(n):
        if v.vocabulary[int(c["row"][j])] == name:
          out["first_seen_cont"] = [round(x, 2) for x in sc.own_pos_to_cont(float(c["x"][j]), float(c["y"][j]))]
          out["side_field"] = int(c["side"][j])
    if v.dones[0]:
      break
  end = {k: hdr(s, v.observations[0, 0], k) for k in start}
  out["hp_drop"] = {k: start[k] - end[k] for k in start}
  return out


def probe_names(v, s, n_dec=1500):
  """Random legal play with the real decks; every entity row name seen on either side, by kind."""
  v.reset([7], sc.HOG26_CF, sc.BEATDOWN_CF)
  rng = np.random.default_rng(0)
  seen = {}
  for _ in range(n_dec):
    r = rng.random(v.masks[0].shape); r[v.masks[0] == 0] = -1; r[:, 0] += 0.9
    v.actions[0] = r.argmax(-1); v.step()
    for seat in (0, 1):
      o = v.observations[0, seat]; n = hdr(s, o, "entity_count"); c = s.columns(o)
      for j in range(n):
        nm = v.vocabulary[int(c["row"][j])]
        seen.setdefault(nm, set()).add((int(c["kind"][j]), int(c["side"][j]) if seat == 0 else 1 - int(c["side"][j])))
    if v.dones[0]:
      v.reset([int(rng.integers(1, 10 ** 6))], sc.HOG26_CF, sc.BEATDOWN_CF)
  return {k: sorted(v_) for k, v_ in sorted(seen.items())}


def main():
  v = VectorBattle(1, 1, install=str(harness.INSTALL), tables=str(harness.TABLES), config=LadderConfig(decision_ticks=2))
  s = v.schema
  v.set_autoreset(False)
  res = {"opp_giant_at_our_left_cell": run_case(v, s, 1, (3, 12)),
         "opp_giant_at_our_right_cell": run_case(v, s, 1, (14, 12)),
         "our_hog_at_our_left_cell": run_case(v, s, 0, (3, 20)),
         "our_hog_at_our_right_cell": run_case(v, s, 0, (14, 20))}
  names = probe_names(v, s)
  res["entity_names"] = {k: [list(x) for x in val] for k, val in names.items()}
  unmapped = []
  for k, val in names.items():
    if any(kind in (1, 2) and side == 1 for kind, side in val) and k not in sc.TOWER_ROWS and k not in sc.UNIT_CF2K:
      unmapped.append(k)
  res["unmapped_enemy_units"] = unmapped
  v.close()
  # checks
  L, Rr = res["opp_giant_at_our_left_cell"], res["opp_giant_at_our_right_cell"]
  ok = (L["first_seen_cont"][0] < 9 and L["hp_drop"]["own_left_hp"] > 0 and L["hp_drop"]["own_right_hp"] == 0 and
        Rr["first_seen_cont"][0] >= 9 and Rr["hp_drop"]["own_right_hp"] > 0 and Rr["hp_drop"]["own_left_hp"] == 0)
  hl, hr = res["our_hog_at_our_left_cell"], res["our_hog_at_our_right_cell"]
  ok2 = (hl["hp_drop"]["enemy_left_hp"] > 0 and hl["hp_drop"]["enemy_right_hp"] == 0 and
         hr["hp_drop"]["enemy_right_hp"] > 0 and hr["hp_drop"]["enemy_left_hp"] == 0)
  res["checks"] = {"opp_flank_maps_to_our_lane": ok, "our_flank_hits_matching_enemy_tower": ok2}
  json.dump(res, open(HERE / "out" / "verify_frame.json", "w"), indent=1)
  print(json.dumps(res["checks"]), json.dumps({k: res[k] for k in list(res)[:4]}), "unmapped", unmapped)


if __name__ == "__main__":
  main()
