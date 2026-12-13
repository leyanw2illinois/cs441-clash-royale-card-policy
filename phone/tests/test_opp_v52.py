"""Tests for ios/server_training/opp_v51.py (OppPlayDetectorV51).  NEW 2026-11-19.

No pytest in this repo: run  python katacr_phone_io/tests/test_opp_v5.py  (calls every test_* function), or
python -m unittest katacr_phone_io/tests/test_opp_v5.py.  Uses the frozen tables (opp_v52_tables.json) for the
end-to-end paths and synthetic frames; KataCR's label list is imported from ~/tools/KataCR.
"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ios", "server_training"))
sys.path.insert(0, os.path.expanduser("~/tools/KataCR"))
import opp_v52 as V  # noqa: E402
from katacr.constants.label_list import unit_list  # noqa: E402

NAMES = list(unit_list)
K = {n: i for i, n in enumerate(NAMES)}
DXY = np.array([0.54, 0.71])          # clock = deploy cell + DXY


def frame(t, boxes):
  """boxes: [(class name, bel, conf, x, y)] -> update() arguments."""
  if not boxes:
    return t, np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros((0, 2))
  cls = np.array([K[b[0]] for b in boxes]); bel = np.array([b[1] for b in boxes])
  conf = np.array([b[2] for b in boxes], float); xy = np.array([[b[3], b[4]] for b in boxes], float)
  return t, cls, bel, conf, xy


def run(det, frames, own=()):
  """feed an empty frame at t = 0 first (the detector ignores its first start_gate_s seconds), then the frames."""
  out = []
  for f in [frame(0.0, [])] + list(frames):
    for r in det.update(*f, own_plays=[o for o in own if o[0] <= f[0]]):
      out.append((f[0], r))
  return out


def clock_play(t0, cell, unit, n_units=1, conf=0.9, bel=1, frames=16, unit_bel=1, dt=0.2):
  """frames of an empty arena, then a deploy clock at cell + DXY with n_units unit boxes above it."""
  cx, cy = cell[0] + DXY[0], cell[1] + DXY[1]
  fr = [frame(t0 - 1.0 + dt * i, []) for i in range(int(1.0 / dt))]
  for i in range(frames):
    t = t0 + dt * i
    b = [("clock", bel, 0.93, cx, cy)] if i < 5 else []
    for u in range(n_units):
      b.append((unit, unit_bel, conf, cx + 0.3 * (u % 4 - 1.5), cy - 0.9 - 0.3 * (u // 4)))
    fr.append(frame(t, b))
  return fr


class TestOppV5(unittest.TestCase):

  def test_names_are_policy_cards(self):
    for n in NAMES:
      c = V.canon(n)
      self.assertTrue(c is None or c in V.POLICY_CARDS, n)
    self.assertEqual(V.canon("spear-goblin"), "spear-goblins")
    self.assertEqual(V.canon("skeleton-dragon"), "skeleton-dragons")
    self.assertEqual(V.canon("zappy"), "zappies")
    self.assertIn("skeleton-army", V.POLICY_CARDS)
    self.assertTrue(set(V.COST) <= set(V.POLICY_CARDS))   # cards without a cost cost 3 (as event_policy data.cost_of)

  def test_policy_table_matches(self):
    ep = os.path.join(HERE, "..", "..", "event_policy")
    try:
      sys.path.insert(0, ep)
      import torch
      from eval_external import load_model
      _, vocab = load_model(os.path.join(ep, "frozen", "pre_v3.pt"), torch.device("cpu"))
    except Exception as e:  # noqa: BLE001
      self.skipTest(f"event policy not importable: {e}")
    self.assertEqual(sorted(c for c in vocab.cards if not c.startswith("<")), sorted(V.POLICY_CARDS))

  def test_clock_names_card(self):
    det = V.OppPlayDetectorV52(NAMES)
    out = run(det, clock_play(10.0, (9, 8), "knight"))
    self.assertEqual(len(out), 1)
    t_known, (t_seen, card, x, y) = out[0]
    self.assertEqual(card, "knight")
    self.assertAlmostEqual(t_seen, 10.0)
    self.assertLessEqual(t_known - t_seen, 0.41)
    self.assertEqual((x, y), (9, 8))
    self.assertEqual(det.events[0]["source"], "clock")
    self.assertIn("knight", det.deck)

  def test_own_play_excluded(self):
    det = V.OppPlayDetectorV52(NAMES)
    own = [(9.0, "knight", 9, 20)]
    out = run(det, clock_play(10.0, (9, 20), "knight", bel=0, unit_bel=0), own=own)
    self.assertEqual(out, [])
    self.assertEqual(det.log[-1]["state"], "own")

  def test_own_card_far_but_visible_is_own(self):
    det = V.OppPlayDetectorV52(NAMES)
    own = [(9.0, "ice-golem", 13, 17)]                  # tap cell 4.5 cells from the clock, ice golem shows up there
    out = run(det, clock_play(10.0, (13, 12.5), "ice-golem", bel=1), own=own)
    self.assertEqual(out, [])

  def test_opponent_clock_next_to_own_play_is_opponent(self):
    det = V.OppPlayDetectorV52(NAMES)
    own = [(9.0, "musketeer", 9, 20)]                   # our musketeer tapped there, but a miner (enemy) shows up
    out = run(det, clock_play(10.0, (9, 20), "miner", bel=1), own=own)
    self.assertEqual([r[1] for _, r in out], ["miner"])

  def test_cycle_excludes_recent_cards(self):
    det = V.OppPlayDetectorV52(NAMES)
    deck = ["knight", "valkyrie", "musketeer", "hog-rider", "fireball", "the-log", "ice-spirit", "cannon"]
    det.deck = {c: 2.0 for c in deck}
    det.plays = [(1.0, "knight", -1), (2.0, "valkyrie", -1), (3.0, "musketeer", -1), (4.0, "hog-rider", -1)]
    cl = {"t0": 10.0, "cell": np.array([9.0, 8.0]), "xy": np.array([9.0, 8.0]) + DXY, "ev": {}, "army": 0}
    post = det.posterior(cl, 10.4)
    for c in ("knight", "valkyrie", "musketeer", "hog-rider"):
      self.assertLess(post[c], post["cannon"])
    best = max((c for c in post if c is not None), key=post.get)
    self.assertIn(best, ("cannon", "ice-spirit"))      # in hand, troop / building with a clock
    # weak evidence for a card just played loses to the same evidence of a card in hand
    cl["ev"] = {"knight": 0.3, "cannon": 0.3}
    post = det.posterior(cl, 10.4)
    self.assertGreater(post["cannon"], post["knight"])

  def test_complete_deck_rules_out_other_cards(self):
    det = V.OppPlayDetectorV52(NAMES)
    deck = ["knight", "valkyrie", "musketeer", "hog-rider", "fireball", "the-log", "ice-spirit", "cannon"]
    det.deck = {c: 2.0 for c in deck}
    cl = {"t0": 10.0, "cell": np.array([9.0, 8.0]), "xy": np.array([9.0, 8.0]) + DXY, "ev": {"pekka": 0.35, "knight": 0.3}, "army": 0}
    post = det.posterior(cl, 10.4)
    self.assertGreater(post["knight"], post["pekka"])

  def test_skeleton_army_vs_skeletons(self):
    det = V.OppPlayDetectorV52(NAMES)
    out = run(det, clock_play(10.0, (9, 8), "skeleton", n_units=12))
    self.assertEqual([r[1] for _, r in out], ["skeleton-army"])
    det = V.OppPlayDetectorV52(NAMES)
    out = run(det, clock_play(10.0, (9, 8), "skeleton", n_units=3))
    self.assertEqual([r[1] for _, r in out], ["skeletons"])

  def test_spear_goblins_name(self):
    det = V.OppPlayDetectorV52(NAMES)
    out = run(det, clock_play(10.0, (9, 8), "spear-goblin", n_units=3))
    self.assertEqual([r[1] for _, r in out], ["spear-goblins"])

  def test_no_clock_known_card_raw_path(self):
    det = V.OppPlayDetectorV52(NAMES)
    det.deck = {"musketeer": 2.0}
    fr = [frame(5.0 + 0.2 * i, []) for i in range(5)]
    fr += [frame(6.0 + 0.2 * i, [("musketeer", 1, 0.5, 4.0, 10.0 + 0.1 * i)]) for i in range(4)]
    out = run(det, fr)
    self.assertEqual([r[1] for _, r in out], ["musketeer"])
    self.assertEqual(det.events[0]["source"], "raw")
    # the same weak boxes of a card not known to be in the deck are not a play
    det = V.OppPlayDetectorV52(NAMES)
    self.assertEqual(run(det, fr), [])

  def test_no_clock_unknown_card_never_raw(self):
    det = V.OppPlayDetectorV52(NAMES)                  # V5.1: the raw path only reports cards already in the deck
    fr = [frame(5.0 + 0.2 * i, []) for i in range(5)]
    fr += [frame(6.0 + 0.2 * i, [("valkyrie", 1, 0.95, 4.0, 10.0 + 0.1 * i)]) for i in range(5)]
    self.assertEqual(run(det, fr), [])

  def test_own_labelled_clock_on_enemy_half_is_not_opponent(self):
    det = V.OppPlayDetectorV52(NAMES)                  # 2nd own clock above an own bridge play, no tap match
    out = run(det, clock_play(10.0, (14, 13), "ice-golem", bel=0, unit_bel=0))
    self.assertEqual(out, [])
    det = V.OppPlayDetectorV52(NAMES, side_need_bel=False)   # V5 rule took it
    self.assertEqual([r[1] for _, r in run(det, clock_play(10.0, (14, 13), "ice-golem", bel=0, unit_bel=0))], ["ice-golem"])

  def test_static_clock_ignored(self):
    det = V.OppPlayDetectorV52(NAMES)
    fr = [frame(2.0 + 0.2 * i, [("clock", 1, 0.3, 0.1, 15.7)]) for i in range(40)]   # low-conf phantom for 8 s
    fr += [frame(10.0 + 0.2 * i, [("clock", 1, 0.9, 0.1, 15.7), ("knight", 1, 0.9, 0.2, 14.8)]) for i in range(15)]
    self.assertEqual(run(det, fr), [])

  def test_log_must_roll_toward_us(self):
    if "the-log" not in V.OppPlayDetectorV52(NAMES).spell_ok:
      self.skipTest("the-log not in the frozen spell list")
    pre = [frame(5.0 + 0.2 * i, []) for i in range(5)]
    toward = pre + [frame(6.0 + 0.2 * i, [("the-log", 1, 0.92, 9.0, 12.0 + 1.5 * i)]) for i in range(4)]
    away = pre + [frame(6.0 + 0.2 * i, [("the-log", 1, 0.92, 9.0, 22.0 - 1.5 * i)]) for i in range(4)]
    self.assertEqual([r[1] for _, r in run(V.OppPlayDetectorV52(NAMES), toward)], ["the-log"])
    self.assertEqual(run(V.OppPlayDetectorV52(NAMES), away), [])

  def test_spell_reported_once_per_cast(self):
    det = V.OppPlayDetectorV52(NAMES)
    if "fireball" not in det.spell_ok:
      self.skipTest("fireball not in the frozen spell list")
    fr = [frame(5.0 + 0.2 * i, []) for i in range(5)]
    fr += [frame(6.0 + 0.2 * i, [("fireball", 1, 0.92, 9.0, 4.0 + 1.0 * i)]) for i in range(3)]   # first sighting
    fr += [frame(7.0 + 0.2 * i, [("fireball", 1, 0.92, 9.0, 16.0 + 1.0 * i)]) for i in range(3)]  # same ball, 12 cells on
    self.assertEqual([r[1] for _, r in run(det, fr)], ["fireball"])
    det = V.OppPlayDetectorV52(NAMES, spell_dedup_s=0.0)                                         # V5 behaviour: twice
    self.assertEqual([r[1] for _, r in run(det, fr)], ["fireball", "fireball"])

  def test_spell_path_and_own_spell(self):
    det = V.OppPlayDetectorV52(NAMES)
    sp = next(c for c, v in det.spell_ok.items() if c == "fireball") if "fireball" in det.spell_ok else None
    if sp is None:
      self.skipTest("fireball not in the frozen spell list")
    fr = [frame(5.0 + 0.2 * i, []) for i in range(5)]
    fr += [frame(6.0 + 0.2 * i, [("fireball", 1, 0.92, 9.0, 24.0)]) for i in range(3)]
    out = run(det, fr)
    self.assertEqual([r[1] for _, r in out], ["fireball"])
    self.assertEqual(det.events[0]["source"], "spell")
    self.assertGreater(det.deck.get("fireball", 0), 0)
    det = V.OppPlayDetectorV52(NAMES)
    self.assertEqual(run(det, fr, own=[(5.4, "fireball", 9, 10)]), [])

  def test_ui_phantom_ignored(self):
    det = V.OppPlayDetectorV52(NAMES)
    fr = [frame(5.0 + 0.2 * i, [("pekka", 1, 0.95, 16.0, -1.7)]) for i in range(30)]
    self.assertEqual(run(det, fr), [])

  def test_streaming_no_lookahead_and_deterministic(self):
    fr = clock_play(10.0, (9, 8), "knight") + clock_play(16.0, (5, 6), "musketeer") + clock_play(22.0, (12, 7), "cannon")
    fr = sorted(fr, key=lambda f: f[0])
    full = run(V.OppPlayDetectorV52(NAMES), fr)
    again = run(V.OppPlayDetectorV52(NAMES), fr)
    self.assertEqual(full, again)
    for cut in (12.0, 18.0):
      pre = run(V.OppPlayDetectorV52(NAMES), [f for f in fr if f[0] <= cut])
      self.assertEqual(pre, [x for x in full if x[0] <= cut])
    self.assertEqual([r[1] for _, r in full], ["knight", "musketeer", "cannon"])


class TestOppV52Rate(unittest.TestCase):
  """frame-rate behaviour (V5.2 only)."""

  def _spell_frames(self, dt, n, conf, card="fireball"):
    fr = [frame(0.0, [])] + [frame(0.0 + dt * i, []) for i in range(1, int(5.0 / dt))]
    t0 = fr[-1][0] + dt
    fr += [frame(t0 + dt * i, [(card, 1, conf, 9.0, 20.0)] if i < n else []) for i in range(6)]
    return fr

  def _run(self, cls, fr):
    det = cls(NAMES)
    return [r for f in fr for r in det.update(*f, own_plays=())]

  def test_same_as_v51_at_5fps(self):
    import opp_v51
    fr = sorted(clock_play(10.0, (9, 8), "knight") + clock_play(16.0, (5, 6), "musketeer"), key=lambda f: f[0])
    a = self._run(opp_v51.OppPlayDetectorV51, [frame(0.0, [])] + fr)
    b = self._run(V.OppPlayDetectorV52, [frame(0.0, [])] + fr)
    self.assertEqual(a, b)
    self.assertEqual([r[1] for r in a], ["knight", "musketeer"])

  def test_single_frame_spell_at_2fps(self):
    import opp_v51
    det = V.OppPlayDetectorV52(NAMES)
    if "fireball" not in det.spell_ok:
      self.skipTest("fireball not in the frozen spell list")
    fr = self._spell_frames(0.5, 1, 0.92)
    self.assertEqual([r[1] for r in self._run(V.OppPlayDetectorV52, fr)], ["fireball"])
    self.assertEqual(self._run(opp_v51.OppPlayDetectorV51, fr), [])            # V5.1 needs 2 frames
    self.assertEqual(self._run(V.OppPlayDetectorV52, self._spell_frames(0.5, 1, 0.80)), [])   # weak single box
    self.assertEqual(self._run(V.OppPlayDetectorV52, self._spell_frames(0.2, 1, 0.92)), [])   # 5 fps: 2 frames needed

  def test_rate_estimate_ignores_gaps(self):
    det = V.OppPlayDetectorV52(NAMES)
    t = 0.0
    for i in range(12):
      det.update(*frame(t, [])); t += 0.2
    det.update(*frame(t + 3.0, []))                    # a 3 s gap (own play being verified)
    self.assertEqual(det.k, 1.0)
    for i in range(12):
      t += 0.55; det.update(*frame(t + 3.0, []))
    self.assertAlmostEqual(det.k, 0.55 / 0.2, places=3)

  def test_gap_no_garbage(self):
    fr = [frame(0.2 * i, []) for i in range(40)]
    fr += [frame(8.0 + 0.55 * i, [("knight", 1, 0.9, 9.0, 8.0)]) for i in range(10)]          # a unit on the field
    fr += [frame(16.0 + 0.55 * i, [("knight", 1, 0.9, 9.0, 8.0 + 0.5 * i)]) for i in range(10)]  # after a 2.5 s gap
    self.assertEqual(self._run(V.OppPlayDetectorV52, fr), [])


def _main():
  n = 0
  for t in (TestOppV5(), TestOppV52Rate()):
    for name in sorted(dir(t)):
      if name.startswith("test_"):
        try:
          getattr(t, name)()
          print("ok  ", name)
        except unittest.SkipTest as e:
          print("skip", name, e)
        n += 1
  print(n, "tests")


if __name__ == "__main__":
  _main()
