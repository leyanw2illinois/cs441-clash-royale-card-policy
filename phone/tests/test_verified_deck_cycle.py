import copy
import json
import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ios"))
from verified_deck_cycle import CORRECTION_SCHEMA, DEFAULT_COSTS, VerifiedDeckCycle, diagnose_saved_events


INITIAL = ["cannon", "skeletons", "hog-rider", "ice-golem", "fireball"]
# This order is observed one card at a time, not given to the tracker.
TRUE_QUEUE = ["cannon", "musketeer", "the-log", "ice-spirit"]


def correction(cards, *, strict=True):
  return {
    "schema": CORRECTION_SCHEMA, "accepted": strict,
    "reason": "accepted" if strict else "assignment_margin_below_threshold",
    "cards": list(cards), "score_margin": 4.0 if strict else .2,
    "hand_score_margin": 4.0, "min_margin": 2.0,
    "min_cost_confidence": .50,
    "hand_costs": [DEFAULT_COSTS[card] for card in cards[1:]],
    "hand_cost_confidence": [.99] * 4,
    "raw_empty_probability": [.0001] * 5,
  }


def rotation_rows(pre, slot, frame_start, *, next_card="verification-next-unknown", fast=False):
  hand = list(pre[1:])
  hand[slot - 1] = pre[0]
  rows = []
  for offset in range(2):
    rows.append({
      "frame_id": frame_start + offset,
      "cards": [next_card, *hand], "verification_usable": True,
      "checks": {"exact_hand_rotation": True},
      "stable_confirmation_frames": offset + 1,
      "verification_source": "fast_hand_rotation" if fast else "visual_deck_rotation",
    })
    if fast:
      rows[-1]["fast_hand_evidence"] = {
        "accepted": True, "independent": True, "fresh": True,
      }
  return rows


class TestVerifiedDeckCycle(unittest.TestCase):
  def setUp(self):
    self.cycle = VerifiedDeckCycle()
    self.cycle.reset("episode-a")
    self.cycle.observe_strict(correction(INITIAL), episode_id="episode-a", frame_id=1)

  def confirm(self, pre, slot, frame, action_id="action-1", rows=None):
    started = self.cycle.begin_play(action_id, slot, pre, episode_id="episode-a")
    self.assertTrue(started["accepted"])
    rows = rotation_rows(pre, slot, frame) if rows is None else rows
    result = self.cycle.confirm_play(
      action_id, slot, pre, rows, episode_id="episode-a", taps_sent=2,
      placement_confirmed=True, card_consumed_confirmed=True,
    )
    return result, rows

  def fully_known(self):
    pre = INITIAL[:]
    true_queue = TRUE_QUEUE[:]
    frame = 2
    for number, slot in enumerate((2, 3, 4), start=1):
      result, _ = self.confirm(pre, slot, frame, f"action-{number}")
      self.assertTrue(result["accepted"])
      played = pre[slot]
      hand = pre[1:]
      hand[slot - 1] = true_queue.pop(0)
      true_queue.append(played)
      pre = [true_queue[0], *hand]
      frame += 2
      self.assertTrue(self.cycle.observe_strict(
        correction(pre), episode_id="episode-a", frame_id=frame,
      )["accepted"])
      frame += 1
    return pre, true_queue, frame

  def test_initial_queue_keeps_three_unknown_positions(self):
    self.assertEqual(self.cycle.queue, ("cannon", None, None, None))
    self.assertFalse(self.cycle.snapshot()["queue_fully_known"])

  def test_rejected_best_guess_cannot_seed_or_fill_next(self):
    cycle = VerifiedDeckCycle()
    cycle.reset("episode-a")
    result = cycle.observe_strict(correction(INITIAL, strict=False), episode_id="episode-a", frame_id=1)
    self.assertFalse(result["accepted"])
    self.assertIsNone(cycle.hand)
    self.confirm(INITIAL, 2, 2)
    raw = ["musketeer", *self.cycle.hand]
    restored, proof = self.cycle.recover_next(correction(raw, strict=False), episode_id="episode-a", frame_id=4)
    self.assertIsNone(restored)
    self.assertEqual(proof["reason"], "current_next_unknown")
    self.assertEqual(self.cycle.queue, (None, None, None, "hog-rider"))

  def test_three_verified_rotations_learn_queue_then_fourth_uses_known_next(self):
    pre, true_queue, frame = self.fully_known()
    self.assertEqual(list(self.cycle.queue), true_queue)
    self.assertTrue(self.cycle.snapshot()["queue_fully_known"])
    for number, slot in enumerate((1, 2, 3, 4, 1), start=4):
      self.assertTrue(self.confirm(pre, slot, frame, f"action-{number}")[0]["accepted"])
      played = pre[slot]
      hand = pre[1:]
      hand[slot - 1] = true_queue.pop(0)
      true_queue.append(played)
      pre = [true_queue[0], *hand]
      frame += 2
      raw = correction(pre, strict=False)
      restored, proof = self.cycle.recover_next(raw, episode_id="episode-a", frame_id=frame)
      self.assertTrue(proof["accepted"])
      self.assertEqual(restored["cards"], pre)
      self.assertEqual(list(self.cycle.queue), true_queue)
      frame += 1
    self.assertEqual(self.cycle.confirmed_plays, 8)

  def test_known_next_replaces_ambiguous_guess_without_weakening_hand_gate(self):
    pre, queue, frame = self.fully_known()
    raw_cards = [queue[1], *pre[1:]]
    raw = correction(raw_cards, strict=False)
    restored, proof = self.cycle.recover_next(raw, episode_id="episode-a", frame_id=frame)
    self.assertTrue(proof["accepted"])
    self.assertEqual(restored["cards"][0], pre[0])
    self.assertEqual(restored["raw_candidate_cards"], raw_cards)
    self.assertEqual(restored["score_margin"], .2)
    self.assertEqual(raw["cards"], raw_cards)

  def test_pending_animation_reads_cannot_change_or_use_memory(self):
    self.cycle.begin_play("action-1", 2, INITIAL, episode_id="episode-a")
    new = ["musketeer", "skeletons", "cannon", "ice-golem", "fireball"]
    observed = self.cycle.observe_strict(correction(new), episode_id="episode-a", frame_id=2)
    self.assertEqual(observed["reason"], "play_pending_observation_ignored")
    self.assertIsNone(self.cycle.recover_next(correction(INITIAL, strict=False), episode_id="episode-a", frame_id=3)[0])
    self.assertEqual(self.cycle.queue, ("cannon", None, None, None))

  def test_wrong_slot_or_manual_hand_change_latches_invalid(self):
    rows = rotation_rows(INITIAL, 1, 2)
    result, _ = self.confirm(INITIAL, 2, 2, rows=rows)
    self.assertFalse(result["accepted"])
    self.assertFalse(self.cycle.snapshot()["valid"])
    self.assertFalse(self.cycle.observe_strict(correction(INITIAL), episode_id="episode-a", frame_id=4)["accepted"])
    self.cycle.reset("episode-a")
    self.cycle.observe_strict(correction(INITIAL), episode_id="episode-a", frame_id=5)
    changed = ["cannon", "ice-spirit", "hog-rider", "ice-golem", "fireball"]
    first = self.cycle.observe_strict(correction(changed), episode_id="episode-a", frame_id=6)
    self.assertFalse(first["accepted"])
    self.assertEqual(first["reason"], "cycle_contradiction_unconfirmed")
    self.assertTrue(first["valid"])
    second = self.cycle.observe_strict(correction(changed), episode_id="episode-a", frame_id=7)
    self.assertFalse(second["accepted"])
    self.assertEqual(second["first_contradiction"]["frame_id"], 6)
    self.assertEqual(self.cycle.invalid_reason, "hand_changed_without_confirmed_play")

  def test_uncertain_or_failed_http_play_clears_every_prior(self):
    self.cycle.begin_play("action-1", 2, INITIAL, episode_id="episode-a")
    self.cycle.fail_play("action-1", "tap2_http_error")
    self.assertIsNone(self.cycle.hand)
    self.assertEqual(self.cycle.queue, (None,) * 4)
    self.assertIsNotNone(self.cycle.invalid_reason)

  def test_exact_duplicate_confirmation_is_idempotent_conflicting_duplicate_invalidates(self):
    result, rows = self.confirm(INITIAL, 2, 2)
    prior = self.cycle.snapshot()
    duplicate = self.cycle.confirm_play(
      "action-1", 2, INITIAL, rows, episode_id="episode-a", taps_sent=2,
      placement_confirmed=True, card_consumed_confirmed=True,
    )
    self.assertTrue(duplicate["accepted"])
    self.assertEqual(duplicate["reason"], "duplicate_confirmation_ignored")
    self.assertEqual(self.cycle.snapshot(), prior)
    conflict = copy.deepcopy(rows)
    conflict[-1]["cards"][1] = "ice-spirit"
    self.assertFalse(self.cycle.confirm_play(
      "action-1", 2, INITIAL, conflict, episode_id="episode-a", taps_sent=2,
      placement_confirmed=True, card_consumed_confirmed=True,
    )["accepted"])
    self.assertEqual(self.cycle.invalid_reason, "conflicting_duplicate_confirmation")

  def test_reset_removes_cycle_and_old_episode_id_cannot_reuse_it(self):
    self.fully_known()
    self.cycle.reset("episode-b")
    self.assertEqual(self.cycle.queue, (None,) * 4)
    self.assertEqual(self.cycle.confirmed_plays, 0)
    self.assertFalse(self.cycle.confirmed_actions)
    restored, proof = self.cycle.recover_next(correction(INITIAL, strict=False), episode_id="episode-a", frame_id=100)
    self.assertIsNone(restored)
    self.assertFalse(proof["accepted"])
    self.assertEqual(self.cycle.invalid_reason, "episode_changed_without_reset")

  def test_strict_known_next_contradiction_is_not_repaired(self):
    changed = ["musketeer", *INITIAL[1:]]
    for frame in (2, 3):
      self.assertFalse(self.cycle.observe_strict(correction(changed), episode_id="episode-a", frame_id=frame)["accepted"])
    self.assertEqual(self.cycle.invalid_reason, "strict_next_contradicts_verified_queue")

  def test_strong_hand_contradiction_is_not_repaired(self):
    changed = ["cannon", "ice-spirit", *INITIAL[2:]]
    for frame in (2, 3):
      restored, _ = self.cycle.recover_next(correction(changed, strict=False), episode_id="episode-a", frame_id=frame)
      self.assertIsNone(restored)
    self.assertEqual(self.cycle.invalid_reason, "strong_hand_read_contradicts_verified_cycle")

  def test_recovery_requires_every_original_hand_evidence_gate(self):
    for patch in (
      {"hand_score_margin": 1.999}, {"min_margin": 1.0},
      {"min_cost_confidence": .49}, {"hand_cost_confidence": [.49] * 4},
      {"hand_costs": [2, 4, 2, 4]}, {"raw_empty_probability": [.20] * 5},
      {"raw_empty_probability": [.001, .001, .001, float("nan"), .001]},
      {"reason": "raw_empty_card"}, {"schema": "unknown"},
    ):
      with self.subTest(patch=patch):
        value = correction(INITIAL, strict=False)
        value.update(patch)
        restored, _ = self.cycle.recover_next(value, episode_id="episode-a", frame_id=2)
        self.assertIsNone(restored)
        self.assertEqual(self.cycle.queue, ("cannon", None, None, None))

  def test_replayed_or_duplicate_confirmation_frames_never_advance(self):
    for ids in ((2, 2), (2, 1), (0, 1)):
      with self.subTest(ids=ids):
        self.setUp()
        rows = rotation_rows(INITIAL, 2, 2)
        for row, frame in zip(rows, ids):
          row["frame_id"] = frame
        result, _ = self.confirm(INITIAL, 2, 2, rows=rows)
        self.assertFalse(result["accepted"])
        self.assertEqual(self.cycle.confirmed_plays, 0)

  def test_invalid_rotation_between_two_good_reads_resets_streak(self):
    rows = rotation_rows(INITIAL, 2, 2)
    invalid = copy.deepcopy(rows[0])
    invalid.update(frame_id=3, verification_usable=False)
    rows[-1]["frame_id"] = 4
    result, _ = self.confirm(INITIAL, 2, 2, rows=[rows[0], invalid, rows[-1]])
    self.assertFalse(result["accepted"])

  def test_fast_confirmation_must_have_two_fresh_independent_proofs(self):
    rows = rotation_rows(INITIAL, 2, 2, fast=True)
    rows[-1]["fast_hand_evidence"]["independent"] = False
    result, _ = self.confirm(INITIAL, 2, 2, rows=rows)
    self.assertFalse(result["accepted"])

  def test_strict_result_with_accepted_prior_reason_cannot_seed(self):
    cycle = VerifiedDeckCycle()
    value = correction(INITIAL)
    value["reason"] = "accepted_verified_deck_cycle_next"
    self.assertFalse(cycle.observe_strict(value, episode_id="uninitialized", frame_id=1)["accepted"])
    self.assertIsNone(cycle.hand)

  def test_queued_known_identity_cannot_be_seen_as_an_unrelated_next(self):
    self.confirm(INITIAL, 2, 2)
    candidate = ["hog-rider", *self.cycle.hand]
    for frame in (4, 5):
      result = self.cycle.observe_strict(correction(candidate), episode_id="episode-a", frame_id=frame)
      self.assertFalse(result["accepted"])
    self.assertEqual(self.cycle.invalid_reason, "strict_next_duplicates_known_queue_card")

  def test_replayed_observation_not_accepted(self):
    self.assertFalse(self.cycle.observe_strict(correction(INITIAL), episode_id="episode-a", frame_id=1)["accepted"])
    restored, proof = self.cycle.recover_next(correction(INITIAL, strict=False), episode_id="episode-a", frame_id=0)
    self.assertIsNone(restored)
    self.assertEqual(proof["reason"], "observation_frame_replayed_or_invalid")

  def test_single_contradiction_held_then_cleared_keeps_memory(self):
    before = self.cycle.snapshot()
    misread = [INITIAL[0], INITIAL[1], "musketeer", *INITIAL[3:]]
    held = self.cycle.observe_strict(correction(misread), episode_id="episode-a", frame_id=2)
    self.assertEqual(held["reason"], "cycle_contradiction_unconfirmed")
    self.assertTrue(held["valid"])
    self.assertTrue(held["contradiction_pending"])
    self.assertEqual(self.cycle.hand, tuple(before["hand"]))
    # the held frame cannot be replayed as the deciding frame
    self.assertEqual(self.cycle.observe_strict(correction(INITIAL), episode_id="episode-a", frame_id=2)["reason"],
                     "observation_frame_replayed_or_invalid")
    cleared = self.cycle.observe_strict(correction(INITIAL), episode_id="episode-a", frame_id=3)
    self.assertTrue(cleared["accepted"])
    self.assertFalse(cleared["contradiction_pending"])
    self.assertEqual(cleared["transient_contradictions_cleared"], 1)
    self.assertEqual(self.cycle.transient_contradictions[0]["cleared_by_frame_id"], 3)
    # an isolated later misread is again only held, not invalidating
    self.assertTrue(self.cycle.observe_strict(correction(misread), episode_id="episode-a", frame_id=4)["valid"])

  def test_pending_contradiction_blocks_play_and_recovery_without_invalidating(self):
    misread = [INITIAL[0], "ice-spirit", *INITIAL[2:]]
    self.cycle.observe_strict(correction(misread), episode_id="episode-a", frame_id=2)
    started = self.cycle.begin_play("action-1", 2, INITIAL, episode_id="episode-a")
    self.assertFalse(started["accepted"])
    self.assertEqual(started["reason"], "contradiction_pending")
    self.assertIsNone(self.cycle.pending)
    restored, proof = self.cycle.recover_next(correction(INITIAL, strict=False), episode_id="episode-a", frame_id=3)
    self.assertIsNone(restored)
    self.assertEqual(proof["reason"], "contradiction_pending_needs_strict_frame")
    self.assertTrue(proof["valid"])
    self.assertTrue(self.cycle.snapshot()["contradiction_pending"])

  def test_different_second_contradiction_also_invalidates(self):
    self.cycle.observe_strict(correction([INITIAL[0], "ice-spirit", *INITIAL[2:]]), episode_id="episode-a", frame_id=2)
    result = self.cycle.observe_strict(correction(["musketeer", *INITIAL[1:]]), episode_id="episode-a", frame_id=3)
    self.assertFalse(result["valid"])
    self.assertEqual(self.cycle.invalid_reason, "strict_next_contradicts_verified_queue")
    self.assertIsNone(self.cycle.hand)
    self.assertFalse(self.cycle.snapshot()["contradiction_pending"])

  def test_reset_clears_pending_contradiction(self):
    self.cycle.observe_strict(correction([INITIAL[0], "ice-spirit", *INITIAL[2:]]), episode_id="episode-a", frame_id=2)
    self.cycle.reset("episode-b")
    snap = self.cycle.snapshot()
    self.assertFalse(snap["contradiction_pending"])
    self.assertEqual(snap["transient_contradictions_cleared"], 0)

  def test_slot_types_and_weakened_constructor_thresholds_rejected(self):
    for slot in (True, 2.0, "2", 0, 5):
      with self.subTest(slot=slot):
        self.setUp()
        self.assertFalse(self.cycle.begin_play("action-1", slot, INITIAL, episode_id="episode-a")["accepted"])
    with self.assertRaises(ValueError):
      VerifiedDeckCycle(min_margin=1.9)
    with self.assertRaises(ValueError):
      VerifiedDeckCycle(min_cost_confidence=.49)

  def test_saved_v18_v20_card_evidence_diagnostics_are_offline_not_live_replay(self):
    root = Path(__file__).resolve().parents[1]
    for tag, confirms, recoverable in (("v18", 3, 45), ("v20", 6, 16)):
      with self.subTest(tag=tag):
        path = root / "ios/test_out" / f"training_camp_base_{tag}_20261011/events.jsonl"
        if not path.exists():
          self.skipTest("historical optional experiment fixture unavailable")
        events = [json.loads(line) for line in path.read_text().splitlines()]
        report = diagnose_saved_events(events, episode_id=tag)
        self.assertFalse(report["live_phone_used"])
        self.assertFalse(report["models_or_gpu_used"])
        self.assertTrue(report["synthetic_probe_frame_ids"])
        self.assertEqual(report["confirmed_cycle_advances"], confirms)
        self.assertEqual(report["card_evidence_recoverable_count"], recoverable)
        self.assertTrue(report["final_cycle"]["queue_fully_known"])
        self.assertEqual(len(report["strict_queue_learning"]), 4)


if __name__ == "__main__":
  unittest.main()
