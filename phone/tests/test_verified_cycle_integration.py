"""No phone/model/GPU: cycle integration through mocked classifier receipts."""

import copy
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ios"))
import training_camp_live as live
import training_camp_shadow as shadow
from tests.test_verified_deck_cycle import INITIAL, correction, rotation_rows


class CorrectorFixture:
  def __init__(self):
    classifier = types.SimpleNamespace(idx2card={str(i): name for i, name in enumerate(shadow.HOG_26_DECK)})
    self.corrector = shadow.KnownDeckCardCorrector(classifier, object())
    self.current_result = correction(INITIAL)
    self.empty = np.full(5, .001)
    self.card_scores = np.ones((5, 8))
    self.corrector._card_probabilities = mock.Mock(side_effect=lambda *_: (
      self.card_scores, self.current_result["cards"], self.empty,
    ))
    self.corrector._cost_probabilities = mock.Mock(return_value=np.ones((4, 5)))

  def read(self, *, cards=None, strict=True):
    if cards is not None:
      self.current_result = correction(cards, strict=strict)
    with mock.patch.object(shadow, "solve_known_deck_assignment", side_effect=lambda *_args, **_kw: copy.deepcopy(self.current_result)):
      return self.corrector.process_part3(np.zeros((3, 3, 3), np.uint8))

  def seed(self):
    self.corrector.reset_verified_cycle("episode-a")
    self.corrector.set_cycle_frame_context("episode-a", 1)
    self.read()

  def runtime(self):
    runtime = live.LiveModelRuntime.__new__(live.LiveModelRuntime)
    runtime.cycle_episode_id = "episode-a"
    runtime.cycle_episode_counter = 1
    runtime.sar = types.SimpleNamespace(
      known_deck_card_corrector=self.corrector,
      visual_fusion=types.SimpleNamespace(ocr=object()), reset=mock.Mock(),
    )
    runtime.policy = types.SimpleNamespace(reset_episode=mock.Mock())
    runtime.aligner = types.SimpleNamespace(reset=mock.Mock())
    return runtime


class TestCycleClassifierIntegration(unittest.TestCase):
  def test_only_original_strict_result_with_context_seeds(self):
    fixture = CorrectorFixture()
    self.assertEqual(fixture.read(), INITIAL)
    self.assertIsNone(fixture.corrector.verified_cycle)
    fixture.corrector.reset_verified_cycle("episode-a")
    fixture.read()
    self.assertIsNone(fixture.corrector.verified_cycle.hand)
    fixture.corrector.set_cycle_frame_context("episode-a", 1)
    fixture.read(cards=INITIAL, strict=False)
    self.assertIsNone(fixture.corrector.verified_cycle.hand)
    fixture.read(cards=INITIAL, strict=True)
    self.assertEqual(fixture.corrector.verified_cycle.queue, ("cannon", None, None, None))

  def test_low_next_margin_recovers_from_known_queue_not_raw_guess(self):
    fixture = CorrectorFixture()
    fixture.seed()
    fixture.corrector.set_cycle_frame_context("episode-a", 2)
    raw = ["musketeer", *INITIAL[1:]]
    self.assertEqual(fixture.read(cards=raw, strict=False), INITIAL)
    diagnostic = fixture.corrector.last_diagnostics
    self.assertEqual(diagnostic["reason"], "accepted_verified_deck_cycle_next")
    self.assertEqual(diagnostic["raw_candidate_cards"], raw)
    self.assertEqual(diagnostic["score_margin"], .2)
    self.assertTrue(diagnostic["verified_deck_cycle"]["accepted"])

  def test_raw_empty_overrides_temporal_memory_and_returns_rejection_sentinel(self):
    fixture = CorrectorFixture()
    fixture.seed()
    prior = fixture.corrector.verified_cycle.snapshot()
    fixture.card_scores[:] = .00001
    fixture.empty[:] = .25
    fixture.corrector.set_cycle_frame_context("episode-a", 2)
    self.assertEqual(fixture.read(cards=INITIAL, strict=False), ["cannon"] * 5)
    self.assertFalse(fixture.corrector.last_diagnostics["accepted"])
    self.assertEqual(fixture.corrector.last_diagnostics["reason"], "raw_empty_card")
    self.assertEqual(fixture.corrector.verified_cycle.snapshot(), prior)

  def test_pending_full_and_fast_reads_cannot_learn_new_next(self):
    fixture = CorrectorFixture()
    fixture.seed()
    runtime = fixture.runtime()
    runtime.begin_verified_play("action-1", 2, INITIAL)
    prior = fixture.corrector.verified_cycle.snapshot()
    post = ["musketeer", "skeletons", "cannon", "ice-golem", "fireball"]
    fixture.corrector.set_cycle_frame_context("episode-a", 2)
    fixture.read(cards=post, strict=True)
    self.assertEqual(fixture.corrector.verified_cycle.snapshot(), prior)
    with mock.patch("training_camp_fast_confirm.read_fast_hand", side_effect=lambda *_args, **_kwargs: (fixture.read(), {})):
      runtime.read_fast_hand(np.zeros((3, 3, 3), np.uint8))
    self.assertEqual(fixture.corrector.verified_cycle.snapshot(), prior)

  def test_fast_read_without_pending_never_borrows_previous_full_context_to_seed(self):
    fixture = CorrectorFixture()
    fixture.corrector.reset_verified_cycle("episode-a")
    fixture.corrector.set_cycle_frame_context("episode-a", 42)
    runtime = fixture.runtime()
    old_context = copy.deepcopy(fixture.corrector.cycle_frame_context)
    with mock.patch("training_camp_fast_confirm.read_fast_hand", side_effect=lambda *_args, **_kwargs: (fixture.read(), {})):
      runtime.read_fast_hand(np.zeros((3, 3, 3), np.uint8))
    self.assertIsNone(fixture.corrector.verified_cycle.hand)
    self.assertEqual(fixture.corrector.cycle_frame_context, old_context)

  def test_fast_read_exception_restores_context_and_cannot_seed(self):
    fixture = CorrectorFixture()
    fixture.corrector.reset_verified_cycle("episode-a")
    fixture.corrector.set_cycle_frame_context("episode-a", 42)
    runtime = fixture.runtime()
    old_context = copy.deepcopy(fixture.corrector.cycle_frame_context)
    def failed_fast(*_args, **_kwargs):
      fixture.read()
      raise ValueError("fake OCR failure")
    with mock.patch("training_camp_fast_confirm.read_fast_hand", side_effect=failed_fast):
      with self.assertRaises(ValueError):
        runtime.read_fast_hand(np.zeros((3, 3, 3), np.uint8))
    self.assertIsNone(fixture.corrector.verified_cycle.hand)
    self.assertEqual(fixture.corrector.cycle_frame_context, old_context)

  def test_confirmed_runtime_action_moves_queue_but_does_not_guess_unobserved_next(self):
    fixture = CorrectorFixture()
    fixture.seed()
    runtime = fixture.runtime()
    runtime.begin_verified_play("action-1", 2, INITIAL)
    rows = rotation_rows(INITIAL, 2, 2, next_card="musketeer")
    result = {
      "suggestion_id": "action-1", "action": [2, 0, 17, 0], "taps_sent": 2,
      "placement_confirmed": True, "card_consumed_confirmed": True,
      "verification": rows,
    }
    self.assertTrue(runtime.confirm_verified_play(result, INITIAL)["accepted"])
    cycle = fixture.corrector.verified_cycle
    self.assertEqual(cycle.queue, (None, None, None, "hog-rider"))
    post = ["musketeer", *cycle.hand]
    fixture.corrector.set_cycle_frame_context("episode-a", 4)
    self.assertEqual(fixture.read(cards=post, strict=False), ["cannon"] * 5)
    self.assertIsNone(cycle.queue[0])
    self.assertEqual(fixture.read(cards=post, strict=True), post)
    self.assertEqual(cycle.queue[0], "musketeer")

  def test_cycle_contradiction_rejects_policy_frame_instead_of_only_logging(self):
    fixture = CorrectorFixture()
    fixture.seed()
    wrong_next = ["musketeer", *INITIAL[1:]]
    for frame in (2, 3):
      fixture.corrector.set_cycle_frame_context("episode-a", frame)
      self.assertEqual(fixture.read(cards=wrong_next), ["cannon"] * 5)
      self.assertFalse(fixture.corrector.last_diagnostics["accepted"])
    self.assertEqual(fixture.corrector.last_diagnostics["reason"], "verified_deck_cycle_invalid")
    self.assertFalse(fixture.corrector.verified_cycle.snapshot()["valid"])
    fixture.corrector.set_cycle_frame_context("episode-a", 4)
    self.assertEqual(fixture.read(cards=INITIAL), ["cannon"] * 5)
    self.assertIsNone(fixture.corrector.verified_cycle.hand)

  def test_single_strict_contradiction_is_held_unusable_then_cleared(self):
    # r3c frame 1011: one badge misread forced Skeletons for Musketeer.
    fixture = CorrectorFixture()
    fixture.seed()
    misread = [INITIAL[0], "musketeer", *INITIAL[2:]]
    fixture.corrector.set_cycle_frame_context("episode-a", 2)
    self.assertEqual(fixture.read(cards=misread), ["cannon"] * 5)
    diag = fixture.corrector.last_diagnostics
    self.assertFalse(diag["accepted"])
    self.assertEqual(diag["reason"], "verified_deck_cycle_contradiction_pending")
    snap = fixture.corrector.verified_cycle.snapshot()
    self.assertTrue(snap["valid"])
    self.assertTrue(snap["contradiction_pending"])
    # weaker evidence cannot clear it, and nothing is usable meanwhile
    fixture.corrector.set_cycle_frame_context("episode-a", 3)
    self.assertEqual(fixture.read(cards=INITIAL, strict=False), ["cannon"] * 5)
    self.assertEqual(fixture.corrector.last_diagnostics["reason"], "verified_deck_cycle_contradiction_pending")
    runtime = fixture.runtime()
    self.assertFalse(runtime.begin_verified_play("action-1", 2, INITIAL)["accepted"])
    self.assertTrue(fixture.corrector.verified_cycle.snapshot()["valid"])
    # the next strict frame agrees with memory: cleared and usable again
    fixture.corrector.set_cycle_frame_context("episode-a", 4)
    self.assertEqual(fixture.read(cards=INITIAL), INITIAL)
    snap = fixture.corrector.verified_cycle.snapshot()
    self.assertFalse(snap["contradiction_pending"])
    self.assertEqual(snap["transient_contradictions_cleared"], 1)
    self.assertTrue(runtime.begin_verified_play("action-1", 2, INITIAL)["accepted"])

  def test_contradiction_held_by_strict_then_confirmed_by_recovery_read_invalidates(self):
    fixture = CorrectorFixture()
    fixture.seed()
    changed = [INITIAL[0], "ice-spirit", *INITIAL[2:]]
    fixture.corrector.set_cycle_frame_context("episode-a", 2)
    fixture.read(cards=changed)
    fixture.corrector.set_cycle_frame_context("episode-a", 3)
    fixture.read(cards=changed, strict=False)
    self.assertEqual(fixture.corrector.last_diagnostics["reason"], "verified_deck_cycle_invalid")
    self.assertEqual(fixture.corrector.verified_cycle.invalid_reason, "strong_hand_read_contradicts_verified_cycle")

  def test_full_runtime_binds_actual_source_frame_before_perception(self):
    fixture = CorrectorFixture()
    fixture.corrector.reset_verified_cycle("episode-a")
    runtime = fixture.runtime()
    image = np.zeros((3, 3, 3), np.uint8)
    def update(received):
      self.assertIs(received, image)
      self.assertEqual(fixture.corrector.cycle_frame_context, {
        "episode_id": "episode-a", "frame_id": 52,
      })
      return None
    runtime.sar.update = mock.Mock(side_effect=update)
    self.assertIsNone(runtime.process(types.SimpleNamespace(frame_id=52, image=image)))
    self.assertIsNone(fixture.corrector.verified_cycle.hand)
    runtime.sar.update.assert_called_once()

  def test_new_episode_resets_cycle_expected_hand_and_policy_history(self):
    fixture = CorrectorFixture()
    fixture.seed()
    fixture.corrector.set_expected_hand(INITIAL[1:])
    runtime = fixture.runtime()
    runtime.begin_verified_play("action-1", 2, INITIAL)
    runtime.reset_episode("episode-b")
    self.assertEqual(runtime.cycle_episode_id, "episode-b")
    self.assertEqual(runtime.cycle_episode_counter, 2)
    self.assertEqual(fixture.corrector.verified_cycle.queue, (None,) * 4)
    self.assertIsNone(fixture.corrector.verified_cycle.pending)
    self.assertIsNone(fixture.corrector.cycle_frame_context)
    self.assertIsNone(fixture.corrector.expected_hand)
    self.assertFalse(fixture.corrector.verified_cycle.confirmed_actions)
    runtime.sar.reset.assert_called_once()
    runtime.policy.reset_episode.assert_called_once()
    runtime.aligner.reset.assert_called_once()


class TestCycleExecutorIntegration(unittest.TestCase):
  def make_loop(self, *, begin_accepted=True, confirm_accepted=True, failure_at=None):
    order = []
    def begin(*_args):
      order.append("begin")
      if failure_at == "begin":
        raise ValueError("begin failure")
      return {"accepted": begin_accepted, "reason": "test-begin"}
    def execute(*_args):
      order.append("execute")
      if failure_at == "execute":
        raise ValueError("tap or verification failure")
      return {
        "event": "action_executed", "evidence_dir": "/private/tmp/cycle-test-not-created",
        "placement_confirmed": True, "card_consumed_confirmed": True,
      }
    def confirm(*_args):
      order.append("confirm")
      if failure_at == "confirm":
        raise ValueError("confirm failure")
      return {"accepted": confirm_accepted, "reason": "test-confirm"}
    def fail(*_args):
      order.append("fail")
      return {"accepted": False}
    loop = live.ResidentBattleLoop.__new__(live.ResidentBattleLoop)
    loop.runtime = types.SimpleNamespace(
      begin_verified_play=mock.Mock(side_effect=begin),
      confirm_verified_play=mock.Mock(side_effect=confirm),
      fail_verified_play=mock.Mock(side_effect=fail),
    )
    loop._execute_impl = mock.Mock(side_effect=execute)
    pending = live.PendingAction({"slot": 2, "x": 0, "y": 17, "delay": 0}, "hog-rider", 4, "suggestion-1")
    tick = types.SimpleNamespace(info={"cards": INITIAL})
    return loop, pending, tick, order

  def test_success_order_binds_begin_before_taps_and_confirmation_after(self):
    loop, pending, tick, order = self.make_loop()
    with mock.patch.object(live, "_atomic_json", side_effect=lambda *_args: order.append("write")):
      result = loop._execute(pending, tick, {})
    self.assertEqual(order, ["begin", "execute", "confirm", "write"])
    self.assertTrue(result["verified_deck_cycle"]["confirmation"]["accepted"])
    loop.runtime.fail_verified_play.assert_not_called()

  def test_begin_rejection_cannot_send_taps(self):
    loop, pending, tick, order = self.make_loop(begin_accepted=False)
    with mock.patch.object(live, "_atomic_json"):
      with self.assertRaises(live.LiveGateRejected):
        loop._execute(pending, tick, {})
    self.assertNotIn("execute", order)
    self.assertNotIn("confirm", order)
    loop.runtime.fail_verified_play.assert_called_once()

  def test_any_begin_tap_or_confirmation_exception_invalidates_pending(self):
    for phase in ("begin", "execute", "confirm"):
      with self.subTest(phase=phase):
        loop, pending, tick, order = self.make_loop(failure_at=phase)
        with mock.patch.object(live, "_atomic_json"):
          with self.assertRaises(ValueError):
            loop._execute(pending, tick, {})
        self.assertEqual(order[-1], "fail")
        loop.runtime.fail_verified_play.assert_called_once()

  def test_confirmation_rejection_preserves_true_play_receipt_then_stops(self):
    loop, pending, tick, order = self.make_loop(confirm_accepted=False)
    written = []
    def write(_path, data):
      order.append("write")
      written.append(copy.deepcopy(data))
    with mock.patch.object(live, "_atomic_json", side_effect=write):
      with self.assertRaises(live.LiveGateRejected):
        loop._execute(pending, tick, {})
    self.assertTrue(written)
    self.assertTrue(written[-1]["placement_confirmed"])
    self.assertTrue(written[-1]["card_consumed_confirmed"])
    self.assertFalse(written[-1]["verified_deck_cycle"]["confirmation"]["accepted"])
    self.assertEqual(order[-1], "fail")

  def test_receipt_write_failure_invalidates_cycle(self):
    loop, pending, tick, order = self.make_loop()
    with mock.patch.object(live, "_atomic_json", side_effect=OSError("fake disk failure")):
      with self.assertRaises(OSError):
        loop._execute(pending, tick, {})
    self.assertEqual(order[-1], "fail")
    loop.runtime.fail_verified_play.assert_called_once()


if __name__ == "__main__":
  unittest.main()
