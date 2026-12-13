"""--next-card-deduction: unknown Next filled from the verified deck cycle.

No phone/model/GPU.  Overnight 2026-11-09: when Next was the evolved-Skeletons
thumbnail the five-card margin never passed, so every frame was rejected and
the bot never played (38/131 games).  These tests pin the opt-in fix and that
it never widens what the memory accepts beyond the cycle invariant.
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ios"))
sys.path.insert(0, str(ROOT))
import training_camp_live as live
from verified_deck_cycle import VerifiedDeckCycle
from tests.test_verified_deck_cycle import correction, rotation_rows
from tests.test_verified_cycle_integration import CorrectorFixture
import training_camp_shadow as shadow

HAND = ("fireball", "the-log", "hog-rider", "cannon")


def cycle_with(queue, hand=HAND, last_frame=10):
  cycle = VerifiedDeckCycle()
  cycle.reset("ep")
  cycle.hand, cycle.queue, cycle.last_frame_id = tuple(hand), tuple(queue), last_frame
  return cycle


def weak(next_card, hand=HAND):
  return correction([next_card, *hand], strict=False)


def probs(**values):
  out = {card: 1e-4 for card in shadow.HOG_26_DECK}
  out.update({key.replace("_", "-"): value for key, value in values.items()})
  return out


class TestDeduceNext(unittest.TestCase):
  def test_single_candidate_is_deduced_even_if_art_prefers_a_queued_card(self):
    cycle = cycle_with((None, "ice-spirit", "ice-golem", "musketeer"))
    restored, proof = cycle.deduce_next(weak("musketeer"), probs(musketeer=.9, skeletons=.05),
                                        episode_id="ep", frame_id=11)
    self.assertEqual(restored["cards"], ["skeletons", *HAND])
    self.assertEqual(restored["reason"], "accepted_deduced_next")
    self.assertEqual(proof["method"], "elimination")
    self.assertEqual(cycle.queue[0], "skeletons")
    # memory now supports a normal begin_play
    self.assertTrue(cycle.begin_play("a1", 1, ["skeletons", *HAND], episode_id="ep")["accepted"])

  def test_several_candidates_need_the_normal_margin(self):
    queue = (None, None, None, "ice-golem")  # candidates musketeer, skeletons, ice-spirit
    cycle = cycle_with(queue)
    restored, proof = cycle.deduce_next(weak("skeletons"), probs(skeletons=.6, musketeer=.35),
                                        episode_id="ep", frame_id=11)
    self.assertIsNone(restored)
    self.assertEqual(proof["reason"], "next_art_margin_below_threshold")
    self.assertEqual(cycle.queue, queue)
    restored, proof = cycle.deduce_next(weak("skeletons"), probs(skeletons=.95, musketeer=.05),
                                        episode_id="ep", frame_id=12)
    self.assertEqual(restored["cards"][0], "skeletons")
    self.assertEqual(proof["method"], "art_within_cycle_candidates")
    self.assertGreaterEqual(proof["next_margin"], 2.0)

  def test_non_candidate_art_cannot_win(self):
    # Art is sure of Musketeer, but Musketeer is verified to be in the queue.
    cycle = cycle_with((None, None, "musketeer", "ice-golem"))
    restored, _ = cycle.deduce_next(weak("musketeer"), probs(musketeer=.99, skeletons=.006, ice_spirit=.004),
                                    episode_id="ep", frame_id=11)
    self.assertIsNone(restored)

  def test_preconditions_fail_closed_without_touching_memory(self):
    queue = (None, "ice-spirit", "ice-golem", "musketeer")
    cases = {
      "hand_does_not_match_verified_cycle": (weak("skeletons", ("fireball", "the-log", "cannon", "hog-rider")), 11),
      "observation_frame_replayed_or_invalid": (weak("skeletons"), 10),
      "not_next_only_margin_rejection": ({**weak("skeletons"), "reason": "cost_confidence_below_threshold"}, 11),
      "four_hand_margin_or_threshold_invalid": ({**weak("skeletons"), "hand_score_margin": 1.0}, 11),
      "hand_cost_or_nonempty_evidence_rejected": ({**weak("skeletons"), "raw_empty_probability": [.0001, .3, .0001, .0001, .0001]}, 11),
    }
    for reason, (corr, frame) in cases.items():
      cycle = cycle_with(queue)
      restored, proof = cycle.deduce_next(corr, probs(skeletons=1.0), episode_id="ep", frame_id=frame)
      self.assertIsNone(restored, reason)
      self.assertEqual(proof["reason"], reason)
      self.assertEqual(cycle.queue, queue)
      self.assertIsNone(cycle.invalid_reason)
      self.assertIsNone(cycle.suspect)

  def test_pending_play_suspect_known_next_and_unseeded_refuse(self):
    cycle = cycle_with(("musketeer", "ice-spirit", "ice-golem", "skeletons"))
    self.assertEqual(cycle.deduce_next(weak("x"), None, episode_id="ep", frame_id=11)[1]["reason"],
                     "next_already_known")
    cycle = cycle_with((None, "ice-spirit", "ice-golem", "musketeer"))
    cycle.suspect = {"frame_id": 10, "reason": "test", "cards": []}
    self.assertEqual(cycle.deduce_next(weak("skeletons"), None, episode_id="ep", frame_id=11)[1]["reason"],
                     "contradiction_pending_needs_strict_frame")
    cycle = cycle_with((None, "ice-spirit", "ice-golem", "musketeer"))
    cycle.pending = {"action_id": "a", "slot": 1, "pre_cards": ()}
    self.assertEqual(cycle.deduce_next(weak("skeletons"), None, episode_id="ep", frame_id=11)[1]["reason"],
                     "play_pending")
    cycle = VerifiedDeckCycle()
    cycle.reset("ep")
    self.assertEqual(cycle.deduce_next(weak("skeletons"), None, episode_id="ep", frame_id=11)[1]["reason"],
                     "next_art_probabilities_missing")
    self.assertIsNone(cycle.hand)  # nothing stored without a decided Next

  def test_inconsistent_memory_is_refused(self):
    cycle = cycle_with((None, "ice-spirit", "fireball", "musketeer"))  # fireball also in hand
    restored, proof = cycle.deduce_next(weak("skeletons"), probs(skeletons=1.0), episode_id="ep", frame_id=11)
    self.assertIsNone(restored)
    self.assertEqual(proof["reason"], "cycle_candidates_inconsistent")

  def test_missing_probabilities_refuse_multi_candidate(self):
    cycle = cycle_with((None, None, "ice-golem", "musketeer"))
    restored, proof = cycle.deduce_next(weak("skeletons"), None, episode_id="ep", frame_id=11)
    self.assertIsNone(restored)
    self.assertEqual(proof["reason"], "next_art_probabilities_missing")

  def test_later_strict_read_disagreeing_with_deduction_is_a_contradiction(self):
    cycle = cycle_with((None, None, None, "ice-golem"))
    cycle.deduce_next(weak("skeletons"), probs(skeletons=.99), episode_id="ep", frame_id=11)
    proof = cycle.observe_strict(correction(["musketeer", *HAND]), episode_id="ep", frame_id=12)
    self.assertFalse(proof["accepted"])
    self.assertTrue(proof["contradiction_pending"])
    cycle.observe_strict(correction(["musketeer", *HAND]), episode_id="ep", frame_id=13)
    self.assertIsNotNone(cycle.invalid_reason)

  def test_full_round_after_deduction_rotates_normally(self):
    cycle = cycle_with((None, "ice-spirit", "ice-golem", "musketeer"))
    cycle.deduce_next(weak("skeletons"), None, episode_id="ep", frame_id=11)
    pre = ["skeletons", *HAND]
    self.assertTrue(cycle.begin_play("a1", 3, pre, episode_id="ep")["accepted"])
    result = cycle.confirm_play("a1", 3, pre, rotation_rows(pre, 3, 12), episode_id="ep", taps_sent=2,
                                placement_confirmed=True, card_consumed_confirmed=True)
    self.assertTrue(result["accepted"])
    self.assertEqual(cycle.hand, ("fireball", "the-log", "skeletons", "cannon"))
    self.assertEqual(cycle.queue, ("ice-spirit", "ice-golem", "musketeer", "hog-rider"))


def tmpl(**values):
  out = {card: 0.30 for card in shadow.HOG_26_DECK}
  out.update({key.replace("_", "-"): value for key, value in values.items()})
  return out


class TestTemplateAndSeeding(unittest.TestCase):
  def test_template_decides_when_art_is_ambiguous(self):
    cycle = cycle_with((None, None, None, "ice-golem"))
    restored, proof = cycle.deduce_next(weak("musketeer"), probs(skeletons=.5, musketeer=.45),
                                        next_template=tmpl(skeletons=.9, musketeer=.6),
                                        template_min_gap=.1, episode_id="ep", frame_id=11)
    self.assertEqual(restored["cards"][0], "skeletons")
    self.assertEqual(proof["method"], "template_within_cycle_candidates")

  def test_template_gap_below_threshold_refuses(self):
    cycle = cycle_with((None, None, None, "ice-golem"))
    restored, proof = cycle.deduce_next(weak("musketeer"), probs(skeletons=.5, musketeer=.45),
                                        next_template=tmpl(skeletons=.65, musketeer=.6),
                                        template_min_gap=.1, episode_id="ep", frame_id=11)
    self.assertIsNone(restored)
    self.assertEqual(proof["reason"], "next_art_margin_below_threshold")

  def test_confident_disagreement_refuses(self):
    cycle = cycle_with((None, None, None, "ice-golem"))
    restored, proof = cycle.deduce_next(weak("musketeer"), probs(musketeer=.95, skeletons=.01),
                                        next_template=tmpl(skeletons=.9, musketeer=.5),
                                        template_min_gap=.1, episode_id="ep", frame_id=11)
    self.assertIsNone(restored)
    self.assertEqual(proof["reason"], "next_art_and_template_disagree")
    self.assertIsNone(cycle.queue[0])

  def test_art_moderately_preferring_another_card_vetoes_template(self):
    cycle = cycle_with((None, None, None, "ice-golem"))
    # art log-margin ln(.6/.2)=1.1: below the 2.0 gate but above the 1.0 veto
    restored, proof = cycle.deduce_next(weak("musketeer"), probs(musketeer=.6, skeletons=.2),
                                        next_template=tmpl(skeletons=.9, musketeer=.5),
                                        template_min_gap=.1, episode_id="ep", frame_id=11)
    self.assertIsNone(restored)
    self.assertEqual(proof["reason"], "next_art_vetoes_template")

  def test_invalid_template_inputs_refuse(self):
    for gap, template, reason in ((0, tmpl(skeletons=.9), "template_gap_threshold_invalid"),
                                  (None, tmpl(skeletons=.9), "template_gap_threshold_invalid"),
                                  (.1, {"skeletons": .9}, "next_template_scores_invalid")):
      cycle = cycle_with((None, None, None, "ice-golem"))
      restored, proof = cycle.deduce_next(weak("musketeer"), probs(skeletons=.5, musketeer=.45),
                                          next_template=template, template_min_gap=gap,
                                          episode_id="ep", frame_id=11)
      self.assertIsNone(restored)
      self.assertEqual(proof["reason"], reason)

  def test_stale_thumbnail_of_a_hand_card_is_never_mapped_to_a_candidate(self):
    # Just after a play the Next slot can still show the card that moved
    # into the hand (here cannon).  Neither cue may then pick a candidate.
    cycle = cycle_with((None, None, None, "ice-golem"))
    restored, proof = cycle.deduce_next(weak("musketeer"), probs(skeletons=.5, musketeer=.45),
                                        next_template=tmpl(cannon=.95, skeletons=.7, musketeer=.4),
                                        template_min_gap=.1, episode_id="ep", frame_id=11)
    self.assertIsNone(restored)
    cycle = cycle_with((None, None, None, "ice-golem"))
    restored, proof = cycle.deduce_next(weak("musketeer"), probs(cannon=.97, skeletons=.02, musketeer=1e-4),
                                        episode_id="ep", frame_id=11)
    self.assertIsNone(restored)
    self.assertEqual(proof["next_art_overall_best"], "cannon")
    self.assertIsNone(cycle.queue[0])

  def test_battle_start_seeds_hand_only_when_next_is_decided(self):
    cycle = VerifiedDeckCycle()
    cycle.reset("ep")
    restored, proof = cycle.deduce_next(weak("musketeer"), probs(skeletons=.5, musketeer=.45),
                                        next_template=tmpl(skeletons=.62, musketeer=.6),
                                        template_min_gap=.1, episode_id="ep", frame_id=1)
    self.assertIsNone(restored)
    self.assertIsNone(cycle.hand)
    restored, proof = cycle.deduce_next(weak("musketeer"), probs(skeletons=.5, musketeer=.45),
                                        next_template=tmpl(skeletons=.9, musketeer=.6),
                                        template_min_gap=.1, episode_id="ep", frame_id=2)
    self.assertEqual(restored["cards"], ["skeletons", *HAND])
    self.assertTrue(proof["seeded_from_hand_read"])
    self.assertEqual(sorted(proof["next_candidates"]), ["ice-golem", "ice-spirit", "musketeer", "skeletons"])
    self.assertEqual(cycle.hand, HAND)
    self.assertEqual(cycle.queue, ("skeletons", None, None, None))
    # a later strict read of the same hand/Next agrees with the seed
    self.assertTrue(cycle.observe_strict(correction(["skeletons", *HAND]), episode_id="ep", frame_id=3)["accepted"])


class TestCorrectorFlag(unittest.TestCase):
  def post_play_fixture(self, flag):
    fixture = CorrectorFixture()
    fixture.corrector.next_card_deduction = flag
    fixture.corrector.reset_verified_cycle("episode-a")
    cycle = fixture.corrector.verified_cycle
    cycle.hand, cycle.queue, cycle.last_frame_id = HAND, (None, "ice-spirit", "ice-golem", "musketeer"), 3
    fixture.corrector.set_cycle_frame_context("episode-a", 4)
    return fixture, cycle

  def test_default_off_keeps_rejection(self):
    fixture, cycle = self.post_play_fixture(False)
    self.assertFalse(shadow.KnownDeckCardCorrector.__new__(shadow.KnownDeckCardCorrector).__dict__.get("next_card_deduction", False))
    self.assertEqual(fixture.read(cards=["musketeer", *HAND], strict=False), ["cannon"] * 5)
    self.assertIsNone(cycle.queue[0])
    self.assertEqual(fixture.corrector.last_diagnostics["reason"], "assignment_margin_below_threshold")

  def test_flag_on_fills_next_and_logs_provenance(self):
    fixture, cycle = self.post_play_fixture(True)
    self.assertEqual(fixture.read(cards=["musketeer", *HAND], strict=False), ["skeletons", *HAND])
    diag = fixture.corrector.last_diagnostics
    self.assertEqual(diag["reason"], "accepted_deduced_next")
    self.assertEqual(diag["verified_deck_cycle"]["method"], "elimination")
    self.assertEqual(diag["raw_candidate_cards"], ["musketeer", *HAND])

  def test_flag_on_uses_classifier_row_zero_for_several_candidates(self):
    fixture, cycle = self.post_play_fixture(True)
    cycle.queue = (None, None, None, "ice-golem")
    deck = list(shadow.HOG_26_DECK)
    fixture.card_scores[0, :] = 1e-4  # only the Next row; hand rows stay non-empty
    fixture.card_scores[0, deck.index("musketeer")] = .5
    fixture.card_scores[0, deck.index("skeletons")] = .45
    self.assertEqual(fixture.read(cards=["skeletons", *HAND], strict=False), ["cannon"] * 5)
    self.assertEqual(fixture.corrector.last_diagnostics["verified_deck_cycle"]["reason"],
                     "next_art_margin_below_threshold")
    fixture.card_scores[0, deck.index("musketeer")] = .01
    fixture.card_scores[0, deck.index("skeletons")] = .98
    fixture.corrector.set_cycle_frame_context("episode-a", 5)
    self.assertEqual(fixture.read(cards=["skeletons", *HAND], strict=False), ["skeletons", *HAND])

  def test_cli_flag_default_off(self):
    self.assertFalse(live.parse_args([]).next_card_deduction)
    self.assertTrue(live.parse_args(["--next-card-deduction"]).next_card_deduction)


class TestMatcher(unittest.TestCase):
  def test_feature_and_choose(self):
    import next_thumbnail as N
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (30, 26, 3), dtype=np.uint8)
    b = rng.integers(0, 255, (30, 26, 3), dtype=np.uint8)
    m = N.NextThumbnailMatcher(np.stack([N.feature(a), N.feature(b)]), ["skeletons", "musketeer"])
    sims = m.similarities(a)
    self.assertAlmostEqual(sims["skeletons"], 1.0, places=5)
    self.assertLess(sims["musketeer"], .5)
    self.assertEqual(N.choose(sims, ["skeletons", "musketeer"])[0], "skeletons")
    self.assertEqual(N.choose(sims, ["skeletons"]), (None, None))
    with self.assertRaises(ValueError):
      N.feature(np.zeros((30, 26, 3), np.uint8))  # no contrast


if __name__ == "__main__":
  unittest.main()
