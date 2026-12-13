"""Clock-anchored opponent play detector (opp_clock.OppPlayDetectorV4) on synthetic frames."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ios" / "server_training"))
import opp_clock as oc  # noqa: E402

UNITS = ["king-tower", "queen-tower", "clock", "knight", "skeleton", "tombstone", "barbarian", "poison"]
KING, QUEEN, CLOCK, KNIGHT, SKEL, TOMB, BARB, POISON = range(8)
DT = 0.2


def towers():
  return [(KING, 1, 0.9, (9, 2)), (QUEEN, 1, 0.9, (3, 5)), (QUEEN, 1, 0.9, (14, 5))]


def arr(units):
  cls = np.array([u[0] for u in units], np.int64)
  bel = np.array([u[1] for u in units], np.int64)
  conf = np.array([u[2] for u in units], np.float64)
  xy = np.array([u[3] for u in units], np.float64).reshape(-1, 2)
  return cls, bel, conf, xy


def run(frames, variant="none", own=(), tracked=None, **kw):
  """frames: per frame a list of (cls, bel, conf, (x, y)); tracked: per frame a list of (cls, bel, (x, y))."""
  det = oc.OppPlayDetectorV4(UNITS, variant=variant, **kw)
  out = []
  for i, units in enumerate(frames):
    t = i * DT
    tr = None
    if tracked is not None:
      tu = tracked[i]
      tr = (np.array([u[0] for u in tu], np.int64), np.array([u[1] for u in tu], np.int64),
            np.array([u[2] for u in tu], np.float32).reshape(-1, 2))
    for p in det.update(t, *arr(units), own_plays=[o for o in own if o[0] - 1.0 <= t], tracked=tr):
      out.append((round(t, 2), round(p[0], 2), p[1], p[2], p[3]))
  return out, det


def clock_at(cell, bel=1, conf=0.93):
  return (CLOCK, bel, conf, (cell[0] + 0.54, cell[1] + 0.71))


def knight_play(start=5, n=12, cell=(9, 8), bel=1):
  frames = [towers() for _ in range(start)]
  for k in range(n):
    f = towers() + [(KNIGHT, bel, 0.8, (cell[0] + 0.5, cell[1] - 0.2 - 0.1 * k))]
    if k < 5:
      f.append(clock_at(cell, bel))
    frames.append(f)
  return frames


def test_clock_and_new_unit_is_one_play_at_the_clock_time():
  out, _ = run(knight_play())
  assert len(out) == 1
  t_known, t_seen, card, x, y = out[0]
  assert card == "knight" and (x, y) == (9, 8)
  assert t_seen == 1.0                      # first frame of the clock
  assert t_known == 1.4                     # third frame with the new knight (early_hits = 3)


def test_clock_next_to_our_own_play_is_not_an_opponent_play():
  own = [(1.0, "knight", 9, 8)]
  out, det = run(knight_play(bel=0), own=own)
  assert out == []
  assert [c["state"] for c in det.log] == ["ours"]
  out, _ = run(knight_play(bel=1), own=own)  # even when the side label says enemy
  assert out == []


def test_unit_without_clock_next_to_its_spawner_is_not_a_play():
  tomb = (TOMB, 1, 0.9, (9, 6))
  frames = [towers() + [tomb] for _ in range(5)]
  frames += [towers() + [tomb, (SKEL, 1, 0.8, (9.5, 7.5)), (SKEL, 1, 0.8, (8.5, 7.5))] for _ in range(10)]
  tracked = [[(u[0], u[1], u[3]) for u in f] for f in frames]
  for variant in ("none", "clock"):
    out, _ = run(frames, variant=variant, tracked=tracked)
    assert out == [], (variant, out)


def test_several_clocks_of_one_multi_unit_card_are_one_play():
  frames = [towers() for _ in range(5)]
  pos = [(7.5, 9.0), (9.0, 9.5), (10.5, 9.0), (8.0, 10.5), (10.0, 10.5)]
  for k in range(10):
    f = towers() + [(BARB, 1, 0.8, (x, y - 0.8 - 0.1 * k)) for x, y in pos]
    if k < 5:
      f += [clock_at((x - 0.5, y - 0.7)) for x, y in pos[:3]] + ([clock_at((9, 10))] if k >= 1 else [])
    frames.append(f)
  out, det = run(frames)
  assert [o[2] for o in out] == ["barbarians"]
  assert sum(c["state"] == "emitted" for c in det.log) == 1


def test_no_double_emission_with_the_fallback_and_spells_come_from_the_fallback():
  frames = knight_play()
  frames += [towers() for _ in range(5)]
  tracked = [[(u[0], u[1], u[3]) for u in f if u[0] != CLOCK] for f in frames]
  # a poison cloud seen by the tracker only (no clock): spell plays come from the v3 fallback
  n0 = len(frames)
  for k in range(8):
    frames.append(towers())
    tracked.append([(u[0], u[1], u[3]) for u in towers()] + [(POISON, 1, (13, 20))])
  for variant in ("clock", "full"):
    out, det = run(frames, variant=variant, tracked=tracked)
    assert sorted(o[2] for o in out) == ["knight", "poison"], (variant, out)
    knight = [o for o in out if o[2] == "knight"][0]
    assert knight[1] == 1.0                 # the clock-path play, not the later tracker play
    assert [e[4] for e in det.emitted if e[1] == "poison"] == ["fallback"]
    assert [o for o in out if o[2] == "poison"][0][1] >= round(n0 * DT, 2)


def test_full_variant_needs_a_clock_for_unseen_troop_cards():
  # a knight seen only by the tracker, no clock anywhere: dropped by the "unseen" gate, kept with gate="none"
  frames = [towers() for _ in range(15)]
  tracked = [[(u[0], u[1], u[3]) for u in towers()] for _ in range(5)]
  tracked += [[(u[0], u[1], u[3]) for u in towers()] + [(KNIGHT, 1, (9.5, 7.5 - 0.1 * k))] for k in range(10)]
  out, _ = run(frames, variant="full", tracked=tracked)
  assert out == []
  out, _ = run(frames, variant="full", tracked=tracked, gate="none")
  assert [o[2] for o in out] == ["knight"]


if __name__ == "__main__":
  n = 0
  for name, fn in list(globals().items()):
    if name.startswith("test_") and callable(fn):
      fn(); n += 1; print("ok", name)
  print(n, "passed")
