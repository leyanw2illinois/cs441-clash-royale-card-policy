import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ios"))
from training_camp_shadow import HAND_ART_CONTRADICTION_VETO, HOG_26_DECK, solve_known_deck_assignment  # noqa: E402
from verified_deck_cycle import VerifiedDeckCycle  # noqa: E402
import hand_variants  # noqa: E402

HAND = ("hog-rider", "the-log", "cannon", "musketeer", "fireball")


def fixture(slot3_art: str, slot3_art_p: float, slot3_cost: int):
  """Next + four playable slots; slot 3 holds the true Musketeer (cost 4)."""
  deck = list(HOG_26_DECK)
  probs = np.full((5, len(deck)), 1e-6)
  for i, card in enumerate(HAND):
    probs[i, deck.index(card)] = .99
  probs[3, :] = 1e-6
  probs[3, deck.index(slot3_art)] = slot3_art_p
  probs[3, deck.index("musketeer")] = max(1e-6, 1 - slot3_art_p - 1e-3) if slot3_art != "musketeer" else slot3_art_p
  probs[3, deck.index("skeletons")] = .011   # as in r3c frame 1011: Skeletons beats Ice Spirit
  fees = np.zeros((4, 5))
  for i, cost in enumerate((2, 3, slot3_cost, 4)):
    fees[i, cost] = .99
  return probs, fees


class HandArtVetoTests(unittest.TestCase):
  def test_default_is_unchanged_and_cost_forces_the_wrong_card(self):
    # r3c frame 1011: art says Musketeer (.987), the badge 4 read as 1
    probs, fees = fixture("musketeer", .987, 1)
    old = solve_known_deck_assignment(probs, fees)
    self.assertTrue(old["accepted"])
    self.assertIn(old["cards"][3], ("skeletons", "ice-spirit"))
    self.assertNotIn("art_contradiction_max", old)

  def test_veto_refuses_strong_art_cost_contradiction(self):
    probs, fees = fixture("musketeer", .987, 1)
    vetoed = solve_known_deck_assignment(probs, fees, art_contradiction_veto=HAND_ART_CONTRADICTION_VETO)
    self.assertFalse(vetoed["accepted"])
    self.assertIsNone(vetoed["cards"])
    self.assertEqual(vetoed["reason"], "art_contradicts_cost_assignment")
    self.assertEqual(vetoed["art_contradiction_card"], "musketeer")
    self.assertEqual(vetoed["art_contradiction_slot"], 3)

  def test_veto_keeps_benign_unknown_portrait(self):
    # today's Musketeer portrait reads as the-log at <= .924 on live frames
    probs, fees = fixture("the-log", .924, 4)
    probs[1, :] = 1e-6
    probs[1, list(HOG_26_DECK).index("the-log")] = .99
    base = solve_known_deck_assignment(probs, fees)
    vetoed = solve_known_deck_assignment(probs, fees, art_contradiction_veto=HAND_ART_CONTRADICTION_VETO)
    self.assertTrue(vetoed["accepted"])
    self.assertEqual(vetoed["cards"], base["cards"])
    self.assertEqual(vetoed["cards"][3], "musketeer")

  def test_invalid_threshold(self):
    probs, fees = fixture("musketeer", .99, 4)
    for value in (0.4, 1.5, float("nan"), float("inf")):
      with self.assertRaises(ValueError):
        solve_known_deck_assignment(probs, fees, art_contradiction_veto=value)

  def test_vetoed_read_cannot_repair_or_move_verified_cycle(self):
    probs, fees = fixture("musketeer", .99, 4)
    seed = solve_known_deck_assignment(probs, fees)
    seed["raw_empty_probability"] = [0.] * 5
    cycle = VerifiedDeckCycle()
    cycle.reset("veto-test")
    self.assertTrue(cycle.observe_strict(seed, episode_id="veto-test", frame_id=1)["accepted"])
    before = cycle.snapshot()
    probs, fees = fixture("musketeer", .99, 1)
    vetoed = solve_known_deck_assignment(probs, fees, art_contradiction_veto=HAND_ART_CONTRADICTION_VETO)
    vetoed["raw_empty_probability"] = [0.] * 5
    restored, proof = cycle.recover_next(vetoed, episode_id="veto-test", frame_id=2)
    self.assertIsNone(restored)
    self.assertFalse(proof["accepted"])
    self.assertEqual(cycle.snapshot(), before)

  def test_offline_variant_matches_live_rule(self):
    for art, p, cost in (("musketeer", .987, 1), ("the-log", .924, 4), ("musketeer", .99, 4)):
      probs, fees = fixture(art, p, cost)
      live = solve_known_deck_assignment(probs, fees, art_contradiction_veto=HAND_ART_CONTRADICTION_VETO)
      base = solve_known_deck_assignment(probs, fees)
      frame = {"accepted": base["accepted"], "cards": base["cards"], "deck_probs": probs.tolist()}
      offline = hand_variants.apply_variant("art_veto", [frame])[0]
      self.assertEqual(offline["accepted"], live["accepted"])


class LiveFlagTests(unittest.TestCase):
  def test_flags_default_off_and_choices_in_sync(self):
    import training_camp_live as live
    import unit_postprocess
    args = live.parse_args([])
    self.assertFalse(args.hand_art_veto)
    self.assertIsNone(args.unit_postprocess)
    self.assertEqual(tuple(live.UNIT_POSTPROCESS_CHOICES), tuple(unit_postprocess.LIVE_VARIANTS))
    self.assertTrue(live.parse_args(["--hand-art-veto"]).hand_art_veto)


if __name__ == "__main__":
  unittest.main()
