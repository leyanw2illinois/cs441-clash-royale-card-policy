"""VerifiedDeckCycle additions for the opt-in pipelined modes (projection, overlapping begin, FIFO confirm).

The default path (begin_play / confirm_play / snapshot) must be unchanged; see also
analysis_play_lock_20261115/stage2/golden_cycle_confirm.py for the replay on every logged run.
"""
import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ios"))
from verified_deck_cycle import CORRECTION_SCHEMA, DEFAULT_COSTS, VerifiedDeckCycle

EP = "episode-p"
HAND = ("skeletons", "hog-rider", "ice-golem", "fireball")
QUEUE = ("cannon", "musketeer", "the-log", "ice-spirit")
PRE_A = ("cannon", *HAND)                                            # play A: slot 2 (hog-rider)
AFTER_A = ("skeletons", "cannon", "ice-golem", "fireball")
QUEUE_A = ("musketeer", "the-log", "ice-spirit", "hog-rider")
PRE_B = ("musketeer", *AFTER_A)                                      # play B: slot 4 (fireball)
AFTER_B = ("skeletons", "cannon", "ice-golem", "musketeer")
QUEUE_B = ("the-log", "ice-spirit", "hog-rider", "fireball")
CHECKS = {
  "recognized_hand_margin": True, "five_unique_known_cards": True, "played_slot_matches_original_next": True,
  "other_slots_unchanged": True, "next_card_changed": True, "all_four_costs_match": True,
  "all_four_costs_confident": True, "no_empty_portrait": True, "exact_hand_rotation": True,
}


def correction(cards):
  return {
    "schema": CORRECTION_SCHEMA, "accepted": True, "reason": "accepted", "cards": list(cards),
    "score_margin": 4.0, "hand_score_margin": 4.0, "min_margin": 2.0, "min_cost_confidence": .50,
    "hand_costs": [DEFAULT_COSTS[card] for card in cards[1:]], "hand_cost_confidence": [.99] * 4,
    "raw_empty_probability": [.0001] * 5,
  }


def rows(proof_of, hand, frames=(20, 24), next_card="the-log", **override):
  out = []
  for frame in frames:
    row = {"frame_id": frame, "verification_usable": True, "verification_source": "pending_tick_rotation",
           "proof_of": proof_of, "cards": [next_card, *hand], "checks": dict(CHECKS), "elixir": 4}
    row.update(override)
    out.append(row)
  return out


def known_cycle():
  """A cycle whose hand and full queue are verified (as after the first eight plays of a game)."""
  cycle = VerifiedDeckCycle()
  cycle.reset(EP)
  cycle.observe_strict(correction(PRE_A), episode_id=EP, frame_id=1)
  cycle.queue = QUEUE                    # learnt over earlier plays; set directly to keep the test short
  return cycle


class TestProjection(unittest.TestCase):
  def test_projection_without_and_with_pending_plays(self):
    cycle = known_cycle()
    state = cycle.projected_state()
    self.assertEqual((state["hand"], state["next"], state["blocked_slots"]), (list(HAND), "cannon", []))
    self.assertTrue(cycle.begin_play("A", 2, PRE_A, episode_id=EP)["accepted"])
    state = cycle.projected_state()
    self.assertEqual((state["hand"], state["queue"], state["blocked_slots"]), (list(AFTER_A), list(QUEUE_A), [2]))
    self.assertEqual(state["pending"], [{"action_id": "A", "slot": 2, "played_card": "hog-rider"}])
    self.assertTrue(cycle.begin_overlapping_play("B", 4, PRE_B, episode_id=EP)["accepted"])
    state = cycle.projected_state()
    self.assertEqual((state["hand"], state["queue"], state["blocked_slots"]), (list(AFTER_B), list(QUEUE_B), [2, 4]))
    self.assertEqual(cycle.pipeline_snapshot()["pending_fifo"], ["A", "B"])

  def test_projection_next_unknown_is_reported_as_none(self):
    cycle = VerifiedDeckCycle()
    cycle.reset(EP)
    cycle.observe_strict(correction(PRE_A), episode_id=EP, frame_id=1)
    cycle.begin_play("A", 2, PRE_A, episode_id=EP)
    state = cycle.projected_state()
    self.assertEqual(state["hand"], list(AFTER_A))
    self.assertIsNone(state["next"])                                  # observation-only ticks

  def test_projection_unavailable_when_invalid_unseeded_or_contested(self):
    cycle = VerifiedDeckCycle()
    cycle.reset(EP)
    self.assertIsNone(cycle.projected_state())
    cycle = known_cycle()
    cycle.suspect = {"frame_id": 3, "reason": "x", "cards": []}
    self.assertIsNone(cycle.projected_state())
    cycle = known_cycle()
    cycle.invalidate("test")
    self.assertIsNone(cycle.projected_state())

  def test_snapshot_keys_are_unchanged_in_every_state(self):
    backup = Path(__file__).resolve().parents[1] / "_backups/verified_deck_cycle.before_play_pipeline_20261115.py"
    spec = importlib.util.spec_from_file_location("cycle_backup_for_keys", backup)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    reference = old.VerifiedDeckCycle()
    reference.reset(EP)
    keys = set(reference.snapshot())
    cycle = known_cycle()
    self.assertEqual(set(cycle.snapshot()), keys)
    cycle.begin_play("A", 2, PRE_A, episode_id=EP)
    cycle.begin_overlapping_play("B", 4, PRE_B, episode_id=EP)
    self.assertEqual(set(cycle.snapshot()), keys)
    self.assertEqual(set(cycle.begin_play("C", 1, PRE_B, episode_id=EP)) - {"accepted", "reason"}, keys)


class TestOverlappingBegin(unittest.TestCase):
  def setUp(self):
    self.cycle = known_cycle()
    self.assertTrue(self.cycle.begin_play("A", 2, PRE_A, episode_id=EP)["accepted"])

  def test_begin_against_projected_state(self):
    out = self.cycle.begin_overlapping_play("B", 4, PRE_B, episode_id=EP)
    self.assertEqual((out["accepted"], out["reason"]), (True, "overlapping_play_pending"))
    self.assertEqual(out["pending_action_id"], "A")
    self.assertEqual(self.cycle.pending_overlap["pre_cards"], PRE_B)

  def test_refusals_that_keep_memory_valid(self):
    for args, reason in ((("B", 2, PRE_B), "slot_still_unconfirmed"),
                         (("A", 4, PRE_B), "play_pending_or_action_id_reused")):
      out = self.cycle.begin_overlapping_play(*args, episode_id=EP)
      self.assertEqual((out["accepted"], out["reason"], out["valid"]), (False, reason, True))
    self.assertTrue(self.cycle.begin_overlapping_play("B", 4, PRE_B, episode_id=EP)["accepted"])
    out = self.cycle.begin_overlapping_play("C", 1, PRE_B, episode_id=EP)
    self.assertEqual((out["accepted"], out["reason"]), (False, "two_plays_already_unconfirmed"))

  def test_projected_next_unknown_refuses(self):
    cycle = VerifiedDeckCycle()
    cycle.reset(EP)
    cycle.observe_strict(correction(PRE_A), episode_id=EP, frame_id=1)
    cycle.begin_play("A", 2, PRE_A, episode_id=EP)
    out = cycle.begin_overlapping_play("B", 4, ("musketeer", *AFTER_A), episode_id=EP)
    self.assertEqual((out["accepted"], out["reason"], out["valid"]), (False, "projected_next_unknown", True))
    self.assertIsNone(cycle.pending_overlap)

  def test_no_pending_play_refuses(self):
    cycle = known_cycle()
    out = cycle.begin_overlapping_play("B", 4, PRE_B, episode_id=EP)
    self.assertEqual((out["accepted"], out["reason"]), (False, "no_unconfirmed_play_to_overlap"))

  def test_contradiction_pending_refuses(self):
    self.cycle.suspect = {"frame_id": 3, "reason": "x", "cards": []}
    out = self.cycle.begin_overlapping_play("B", 4, PRE_B, episode_id=EP)
    self.assertEqual(out["reason"], "contradiction_pending")

  def test_wrong_pre_hand_invalidates(self):
    for pre in (PRE_A, ("the-log", *AFTER_A), ("musketeer", *HAND), ("musketeer", "skeletons", "cannon", "ice-golem")):
      cycle = known_cycle()
      cycle.begin_play("A", 2, PRE_A, episode_id=EP)
      out = cycle.begin_overlapping_play("B", 4, pre, episode_id=EP)
      self.assertEqual((out["accepted"], out["reason"], out["valid"]), (False, "pre_action_hand_not_projected_state", False))
      self.assertIsNone(cycle.pending)

  def test_invalid_request_and_episode_change_invalidate(self):
    out = self.cycle.begin_overlapping_play("B", 5, PRE_B, episode_id=EP)
    self.assertEqual((out["reason"], out["valid"]), ("invalid_play_request", False))
    cycle = known_cycle()
    cycle.begin_play("A", 2, PRE_A, episode_id=EP)
    out = cycle.begin_overlapping_play("B", 4, PRE_B, episode_id="other")
    self.assertEqual((out["reason"], out["valid"]), ("cycle_invalid", False))

  def test_strict_observation_still_ignored_while_pending(self):
    self.cycle.begin_overlapping_play("B", 4, PRE_B, episode_id=EP)
    out = self.cycle.observe_strict(correction(("the-log", *AFTER_B)), episode_id=EP, frame_id=30)
    self.assertEqual(out["reason"], "play_pending_observation_ignored")


class TestFifoConfirm(unittest.TestCase):
  def setUp(self):
    self.cycle = known_cycle()
    self.cycle.begin_play("A", 2, PRE_A, episode_id=EP)

  def confirm(self, ids, proof, valid=True):
    out = self.cycle.confirm_pending_plays(ids, proof, episode_id=EP)
    if not valid:
      self.assertFalse(out["accepted"])
      self.assertFalse(out["valid"])
      self.assertIsNone(self.cycle.pending)
      self.assertIsNone(self.cycle.pending_overlap)
    return out

  def test_single_play_confirms_from_its_own_rows(self):
    out = self.confirm(["A"], rows("A", AFTER_A, next_card="musketeer"))
    self.assertEqual((out["accepted"], out["reason"], out["played_cards"]), (True, "confirmed_cycle_advanced", ["hog-rider"]))
    self.assertEqual((tuple(out["hand"]), tuple(out["queue"])), (AFTER_A, QUEUE_A))
    self.assertIsNone(self.cycle.pending)
    self.assertEqual((self.cycle.last_frame_id, self.cycle.confirmed_plays), (24, 1))
    # memory works again afterwards: the next strict frame is learnt
    out = self.cycle.observe_strict(correction(PRE_B), episode_id=EP, frame_id=25)
    self.assertEqual(out["reason"], "strict_next_observed")

  def test_head_then_second_from_later_rows(self):
    self.cycle.begin_overlapping_play("B", 4, PRE_B, episode_id=EP)
    out = self.confirm(["A"], rows("A", AFTER_A))
    self.assertTrue(out["accepted"])
    self.assertEqual(self.cycle.pending["action_id"], "B")
    self.assertIsNone(self.cycle.pending_overlap)
    out = self.confirm(["B"], rows("B", AFTER_B, frames=(30, 34)))
    self.assertTrue(out["accepted"])
    self.assertEqual((tuple(out["hand"]), tuple(out["queue"])), (AFTER_B, QUEUE_B))
    self.assertEqual(self.cycle.confirmed_plays, 2)

  def test_both_plays_from_the_same_rows(self):
    self.cycle.begin_overlapping_play("B", 4, PRE_B, episode_id=EP)
    out = self.confirm(["A", "B"], rows("B", AFTER_B))
    self.assertEqual((out["accepted"], out["played_cards"], out["confirmed_action_ids"]), (True, ["hog-rider", "fireball"], ["A", "B"]))
    self.assertEqual((tuple(out["hand"]), tuple(out["queue"])), (AFTER_B, QUEUE_B))
    self.assertIsNone(self.cycle.pending)
    self.assertEqual(self.cycle.confirmed_plays, 2)

  def test_head_alone_from_rows_proving_the_later_play(self):
    self.cycle.begin_overlapping_play("B", 4, PRE_B, episode_id=EP)
    out = self.confirm(["A"], rows("B", AFTER_B))
    self.assertTrue(out["accepted"])
    self.assertEqual(self.cycle.pending["action_id"], "B")
    self.assertEqual(tuple(out["hand"]), AFTER_A)
    # the same rows cannot be reused for B (frames already used)
    self.confirm(["B"], rows("B", AFTER_B), valid=False)

  def test_failures_invalidate(self):
    cases = {
      "not_fifo_head": (["B"], rows("A", AFTER_A)),
      "unknown_id": (["Z"], rows("A", AFTER_A)),
      "too_many_ids": (["A", "B"], rows("A", AFTER_A)),
      "fast_source": (["A"], rows("A", AFTER_A, verification_source="fast_hand_rotation")),
      "no_source": (["A"], rows("A", AFTER_A, verification_source=None)),
      "not_usable": (["A"], rows("A", AFTER_A, verification_usable=False)),
      "single_row": (["A"], rows("A", AFTER_A, frames=(20,))),
      "wrong_hand": (["A"], rows("A", HAND)),
      "proof_of_missing": (["A"], rows(None, AFTER_A)),
      "proof_of_unknown": (["A"], rows("Q", AFTER_A)),
      "frame_not_increasing": (["A"], rows("A", AFTER_A, frames=(24, 24))),
      "frame_already_used": (["A"], rows("A", AFTER_A, frames=(1, 2))),
      "check_false": (["A"], rows("A", AFTER_A, checks={**CHECKS, "all_four_costs_match": False})),
      "no_exact_rotation_check": (["A"], rows("A", AFTER_A, checks={"other": True})),
      "empty_checks": (["A"], rows("A", AFTER_A, checks={})),
      "rows_not_a_list": (["A"], None),
      "nan": (["A"], rows("A", AFTER_A, elixir=float("nan"))),
      "ids_not_a_list": ("A", rows("A", AFTER_A)),
      "duplicate_cards": (["A"], rows("A", ("skeletons", "skeletons", "ice-golem", "fireball"))),
    }
    for name, (ids, proof) in cases.items():
      with self.subTest(name):
        self.cycle = known_cycle()
        self.cycle.begin_play("A", 2, PRE_A, episode_id=EP)
        self.confirm(ids, proof, valid=False)

  def test_overlap_failures_invalidate(self):
    cases = {
      "both_from_head_rows": (["A", "B"], rows("A", AFTER_A)),
      "mixed_proof_of": (["A"], rows("A", AFTER_A, frames=(20,)) + rows("B", AFTER_B, frames=(24,))),
      "hand_changes_between_rows": (["A", "B"], rows("B", AFTER_B, frames=(20,)) +
                                    rows("B", ("skeletons", "cannon", "fireball", "musketeer"), frames=(24,))),
      "second_before_first": (["B", "A"], rows("B", AFTER_B)),
    }
    for name, (ids, proof) in cases.items():
      with self.subTest(name):
        self.cycle = known_cycle()
        self.cycle.begin_play("A", 2, PRE_A, episode_id=EP)
        self.cycle.begin_overlapping_play("B", 4, PRE_B, episode_id=EP)
        self.confirm(ids, proof, valid=False)

  def test_bad_row_breaks_the_streak(self):
    proof = rows("A", AFTER_A, frames=(20,)) + rows("A", HAND, frames=(22,)) + rows("A", AFTER_A, frames=(24,))
    self.confirm(["A"], proof, valid=False)
    self.cycle = known_cycle()
    self.cycle.begin_play("A", 2, PRE_A, episode_id=EP)
    proof = rows("A", HAND, frames=(18,)) + rows("A", AFTER_A, frames=(20, 24))
    self.assertTrue(self.confirm(["A"], proof)["accepted"])

  def test_nothing_pending_or_wrong_episode(self):
    cycle = known_cycle()
    out = cycle.confirm_pending_plays(["A"], rows("A", AFTER_A), episode_id=EP)
    self.assertEqual((out["accepted"], out["valid"]), (False, False))
    out = self.cycle.confirm_pending_plays(["A"], rows("A", AFTER_A), episode_id="other")
    self.assertEqual((out["reason"], out["valid"]), ("cycle_invalid", False))

  def test_confirmed_rotation_duplicating_a_known_card_is_a_contradiction(self):
    self.cycle.queue = ("cannon", "musketeer", "the-log", "hog-rider")       # corrupt memory: hog-rider twice
    out = self.confirm(["A"], rows("A", AFTER_A))
    self.assertEqual((out["accepted"], out["reason"], out["valid"]), (False, "cycle_contradiction", False))


if __name__ == "__main__":
  unittest.main()
