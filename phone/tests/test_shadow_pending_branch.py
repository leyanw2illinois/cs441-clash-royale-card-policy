"""KnownDeckCardCorrector.process_part3 pending branch (opt-in pipelined modes): mocked classifiers, no models."""

import copy
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ios"))
import training_camp_shadow as shadow
import training_camp_fast_confirm as fast_confirm

PRE = ["cannon", "skeletons", "hog-rider", "ice-golem", "fireball"]           # next, h1..h4
PROJECTED = ["musketeer", "skeletons", "cannon", "ice-golem", "fireball"]     # after playing slot 2 (hog-rider)


def solver_result(cards, accepted=True, reason="accepted"):
  return {
    "schema": shadow.CARD_CORRECTION_SCHEMA, "accepted": accepted, "reason": reason, "cards": list(cards),
    "hand_costs": [shadow.HOG_26_COSTS[c] for c in cards[1:]], "hand_cost_confidence": [.99] * 4,
    "score_margin": 4.0, "hand_score_margin": 4.0, "min_margin": 2.0, "min_cost_confidence": .5,
  }


class Fixture:
  def __init__(self):
    classifier = types.SimpleNamespace(idx2card={str(i): name for i, name in enumerate(shadow.HOG_26_DECK)})
    self.corrector = shadow.KnownDeckCardCorrector(classifier, object())
    self.result = solver_result(PRE)
    self.empty = np.full(5, .001)
    self.corrector._card_probabilities = mock.Mock(side_effect=lambda *_: (np.ones((5, 8)), self.result["cards"], self.empty))
    self.corrector._cost_probabilities = mock.Mock(return_value=np.ones((4, 5)))

  def read(self):
    with mock.patch.object(shadow, "solve_known_deck_assignment",
                           side_effect=lambda *_a, **_k: copy.deepcopy(self.result)):
      return self.corrector.process_part3(np.zeros((3, 3, 3), np.uint8))

  def pending(self, similarity=(1.0, 0.0, 0.95, 0.97), blocked=(2,), next_known=True, projected=PROJECTED):
    self.corrector.set_pending_frame_context(projected_cards=projected, blocked_slots=blocked,
                                             similarity=list(similarity), next_known=next_known, frame_id=7)


class TestPendingBranch(unittest.TestCase):
  def test_inert_without_context(self):
    fixture = Fixture()
    self.assertIsNone(fixture.corrector.pending_frame_context)
    self.assertEqual(fixture.read(), PRE)
    self.assertNotIn("pending_raw_correction", fixture.corrector.last_diagnostics)
    fixture.pending()
    fixture.corrector.clear_pending_frame_context()
    self.assertEqual(fixture.read(), PRE)
    self.assertEqual(fixture.corrector.last_diagnostics["reason"], "accepted")

  def test_played_slot_empty_returns_projected_hand_and_keeps_raw_verdict(self):
    fixture = Fixture()
    fixture.empty[2] = 5.0                                    # slot 2 reads EMPTY (argmax)
    fixture.pending()
    self.assertEqual(fixture.read(), PROJECTED)
    diag = fixture.corrector.last_diagnostics
    self.assertEqual((diag["accepted"], diag["reason"]), (True, "accepted_pending_partial_hand"))
    self.assertEqual((diag["pending_raw_correction"]["accepted"], diag["pending_raw_correction"]["reason"]),
                     (False, "raw_empty_card"))
    self.assertEqual(diag["pending_raw_correction"]["cards"], PRE)
    self.assertTrue(diag["pending_partial_hand"]["unaffected_slots_pass"])
    self.assertEqual([item["slot"] for item in diag["pending_partial_hand"]["unaffected_slots"]], [1, 3, 4])

  def test_changed_or_empty_unaffected_slot_is_the_sentinel(self):
    for similarity, empty_slot in (((1.0, 0.0, 0.59, 0.97), None), ((1.0, 0.0, 0.95, float("nan")), None),
                                   ((1.0, 0.0, 0.95, 0.97), 3)):
      fixture = Fixture()
      if empty_slot is not None:
        fixture.empty[empty_slot] = 0.25
      fixture.pending(similarity=similarity)
      self.assertEqual(fixture.read(), [shadow.HOG_26_DECK[0]] * 5)
      diag = fixture.corrector.last_diagnostics
      self.assertEqual((diag["accepted"], diag["reason"], diag["cards"]), (False, "pending_unaffected_slots_changed", None))

  def test_verified_cycle_is_not_consulted_while_pending(self):
    fixture = Fixture()
    fixture.corrector.reset_verified_cycle("ep")
    fixture.corrector.set_cycle_frame_context("ep", 1)
    fixture.read()                                            # strict seed
    snapshot = fixture.corrector.verified_cycle.snapshot()
    fixture.result = solver_result(["ice-spirit", "musketeer", "the-log", "skeletons", "cannon"])   # a contradiction
    fixture.corrector.set_cycle_frame_context("ep", 2)
    fixture.pending()
    fixture.read()
    self.assertEqual(fixture.corrector.verified_cycle.snapshot(), snapshot)
    self.assertNotIn("verified_deck_cycle", fixture.corrector.last_diagnostics)

  def test_two_blocked_slots(self):
    fixture = Fixture()
    projected = ["the-log", "skeletons", "cannon", "ice-golem", "musketeer"]
    fixture.empty[2] = fixture.empty[4] = 5.0
    fixture.pending(blocked=(2, 4), similarity=(0.9, 0.0, 0.9, 0.0), projected=projected)
    self.assertEqual(fixture.read(), projected)

  def test_raw_verdict_feeds_the_unchanged_rotation_validator(self):
    fixture = Fixture()
    rotated = ["musketeer", "skeletons", "cannon", "ice-golem", "fireball"]
    fixture.result = solver_result(rotated, accepted=False, reason="assignment_margin_below_threshold")
    fixture.result["raw_empty_probability"] = [.001] * 5
    fixture.pending()
    fixture.read()
    raw = fixture.corrector.last_diagnostics["pending_raw_correction"]
    accepted, evidence = fast_confirm.validate_fast_rotation({"time": 50, "elixir": 4, "card_correction": raw},
                                                             pre_cards=PRE, selected_slot=2)
    self.assertIsNotNone(accepted, evidence)
    self.assertTrue(all(evidence["checks"].values()))

  def test_malformed_context_raises(self):
    corrector = Fixture().corrector
    bad = (dict(projected_cards=PROJECTED[:4]), dict(projected_cards=["musketeer"] * 5),
           dict(projected_cards=[*PROJECTED[:4], "golem"]), dict(blocked_slots=()), dict(blocked_slots=(1, 2, 3)),
           dict(blocked_slots=(5,)), dict(blocked_slots=(2, 2)), dict(blocked_slots=(True,)),
           dict(similarity=[1.0, 1.0, 1.0]), dict(similarity="1111"), dict(next_known=1))
    for override in bad:
      kwargs = dict(projected_cards=PROJECTED, blocked_slots=(2,), similarity=[1, 0, 1, 1], next_known=True, frame_id=3)
      kwargs.update(override)
      with self.subTest(override=override), self.assertRaises(ValueError):
        corrector.set_pending_frame_context(**kwargs)
    self.assertIsNone(corrector.pending_frame_context)


if __name__ == "__main__":
  unittest.main()
