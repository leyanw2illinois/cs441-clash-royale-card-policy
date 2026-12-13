"""Regression tests for the 2026-11-07 offline timing/verification fixes.

Covers: capture-clock timer continuity, evidence-only frames, slow but valid
placement proofs, Fireball-only enemy-half targeting, stale frames entering
and policy history as observations.
No phone, WDA or network is used.
"""
import json
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ios"))
import training_camp_live as live  # noqa: E402
import training_camp_fast_confirm as fast  # noqa: E402
import friendly_battle_live as friendly  # noqa: E402
import timer_schedule  # noqa: E402


def textured(seed=7, shape=(1398, 645, 3)):
  return np.random.default_rng(seed).integers(0, 255, shape, dtype=np.uint8)


class Frame:
  def __init__(self, frame_id, captured_monotonic, image):
    self.frame_id = frame_id
    self.captured_monotonic = captured_monotonic
    self.image = image


class GuardClock:
  def __init__(self): self.now = 0.0


class TestTimerClockContinuity(unittest.TestCase):
  def setUp(self):
    self.image = textured()
    self.guard = live.BattleContinuityGuard(self.image, "2.16", None)
    self.clock = GuardClock()
    patcher = mock.patch.object(live.time, "monotonic", side_effect=lambda: self.clock.now)
    patcher.start()
    self.addCleanup(patcher.stop)
    self.next_id = 0

  def check(self, captured_at, timer, *, evidence=False, age=0.9, image=None, frame_id=None):
    if frame_id is None:
      self.next_id += 1
      frame_id = self.next_id
    self.clock.now = captured_at + age
    frame = Frame(frame_id, captured_at, self.image if image is None else image)
    method = self.guard.validate_evidence if evidence else self.guard.validate
    return method(frame, timer)

  def test_real_2026_10_15_stop_sequence_is_now_accepted(self):
    # Accepted ticks before the stop, then the first accepted frame after nine
    # stale skips (13.73 s of capture time), timer read from real pixels = 111.
    for captured_at, timer in ((133054.794, 95), (133055.781, 96), (133056.769, 97)):
      self.check(captured_at, timer)
    proof = self.check(133070.500, 111)
    self.assertTrue(proof["timer_compared"])
    self.assertEqual(proof["timer_step"], 14)
    self.assertLess(abs(proof["timer_clock_drift"]), 1.0)

  def test_real_early_10_9_second_gap_is_accepted(self):
    self.check(132971.0, 12)
    self.check(132981.865, 23)

  def test_old_guard_would_have_rejected_the_real_sequence(self):
    old_step_bound = live.MAX_TIMER_STEP
    self.assertGreater(111 - 97, old_step_bound)

  def test_ocr_jump_inside_one_second_is_rejected(self):
    # The former fixed 0..12 s bound accepted this misread.
    self.check(100.0, 97)
    with self.assertRaisesRegex(live.LiveGateRejected, "discontinuity: 97 -> 109"):
      self.check(101.0, 109)

  def test_rewind_and_frozen_timer_are_rejected(self):
    self.check(100.0, 97)
    with self.assertRaisesRegex(live.LiveGateRejected, "discontinuity"):
      self.check(100.5, 96)
    guard = live.BattleContinuityGuard(self.image, "2.16", None)
    self.guard = guard
    self.check(200.0, 50)
    with self.assertRaisesRegex(live.LiveGateRejected, "discontinuity: 50 -> 50"):
      self.check(205.0, 50)

  def test_drift_boundary(self):
    self.check(100.0, 10)
    self.check(103.0, 15)          # step 5 over 3.0 s: drift +2.0, allowed
    self.check(107.0, 17)          # step 2 over 4.0 s: drift -2.0, allowed
    with self.assertRaisesRegex(live.LiveGateRejected, "discontinuity: 17 -> 20"):
      self.check(107.5, 20)        # step 3 over 0.5 s: drift +2.5, rejected

  def test_timer_none_keeps_reference_and_every_other_check(self):
    self.check(100.0, 40)
    proof = self.check(100.4, None)
    self.assertFalse(proof["timer_compared"])
    self.assertEqual(self.guard.last_timer, 40)
    self.assertEqual(self.guard.last_timer_monotonic, 100.0)
    with self.assertRaisesRegex(live.LiveGateRejected, "replayed"):
      self.check(100.5, None, frame_id=self.next_id)
    with self.assertRaisesRegex(live.LiveGateRejected, "ratio"):
      self.check(100.6, None, image=textured(shape=(1280, 1280, 3)))
    with self.assertRaisesRegex(live.LiveGateRejected, "anchor"):
      self.check(100.7, None, image=textured(seed=99))

  def test_evidence_frames_skip_only_the_age_budget(self):
    self.check(100.0, 40)
    with self.assertRaisesRegex(live.LiveGateRejected, "stale"):
      self.check(101.0, 41, age=1.5)
    proof = self.check(101.1, 41, evidence=True, age=1.5)
    self.assertFalse(proof["freshness_required"])
    self.assertGreater(proof["frame_age_ms"], 1000)
    with self.assertRaisesRegex(live.LiveGateRejected, "discontinuity"):
      self.check(101.5, 52, evidence=True, age=1.5)
    with self.assertRaisesRegex(live.LiveGateRejected, "outside the safe live window"):
      self.check(102.0, live.MAX_TIMER + 1, evidence=True)

  def test_friendly_identity_anchor_also_applies_to_evidence_frames(self):
    guard = friendly.FriendlyGuard(self.image, "2.16")
    changed = self.image.copy()
    height, width = changed.shape[:2]
    changed[int(.035 * height):int(.105 * height), :int(.66 * width)] = textured(
      seed=3, shape=(int(.105 * height) - int(.035 * height), int(.66 * width), 3))
    self.clock.now = 10.5
    guard.validate_evidence(Frame(1, 10.0, self.image), 5)
    # friendly_battle_live may hold its own training_camp_live module object
    # when other test files load it by path; use that module's exception.
    with self.assertRaisesRegex(friendly.live.LiveGateRejected, "identity anchor"):
      guard.validate_evidence(Frame(2, 11.0, changed), 6)


class TestFastStreakFreshness(unittest.TestCase):
  PRE = ["ice-golem", "ice-spirit", "the-log", "skeletons", "cannon"]

  def rotation(self):
    post = ["fireball", "ice-golem", "the-log", "skeletons", "cannon"]
    return {"time": 20, "elixir": 7, "cards": post}

  def test_slow_reads_count_only_when_freshness_not_required(self):
    accepted = {"cards": ["fireball", "ice-golem", "the-log", "skeletons", "cannon"], "checks": {}}
    with mock.patch.object(fast, "validate_fast_rotation", return_value=(accepted, {"checks": {}})):
      strict = fast.FastHandStreak(self.PRE, 1)
      strict.observe(types.SimpleNamespace(frame_id=1, captured_monotonic=10.0), {}, now=11.5)
      result, proof = strict.observe(types.SimpleNamespace(frame_id=2, captured_monotonic=10.5), {}, now=12.0)
      self.assertIsNone(result)
      self.assertEqual(proof["reason"], "confirmation_frame_stale_or_replayed")
      relaxed = fast.FastHandStreak(self.PRE, 1, require_fresh=False)
      relaxed.observe(types.SimpleNamespace(frame_id=1, captured_monotonic=10.0), {}, now=11.5)
      result, proof = relaxed.observe(types.SimpleNamespace(frame_id=2, captured_monotonic=10.5), {}, now=12.0)
      self.assertIsNotNone(result)
      self.assertFalse(proof["fresh"])
      self.assertFalse(proof["freshness_required"])
      # Independence is still required.
      replay = fast.FastHandStreak(self.PRE, 1, require_fresh=False)
      replay.observe(types.SimpleNamespace(frame_id=5, captured_monotonic=10.0), {}, now=11.5)
      result, proof = replay.observe(types.SimpleNamespace(frame_id=5, captured_monotonic=10.0), {}, now=11.6)
      self.assertIsNone(result)
      self.assertFalse(proof["independent"])


PRE = ["fireball", "ice-spirit", "cannon", "the-log", "skeletons"]
POST = ["hog-rider", "fireball", "cannon", "the-log", "skeletons"]


class EvidenceGuard:
  def __init__(self): self.kinds = []
  def validate(self, captured, timer):
    self.kinds.append("fresh")
    return {"frame_id": captured.frame_id, "timer": timer, "ratio": "2.22"}
  def validate_evidence(self, captured, timer):
    self.kinds.append("evidence")
    return {"frame_id": captured.frame_id, "timer": timer, "ratio": "2.22"}


class Client:
  def __init__(self): self.taps = []
  def active_app(self): return {"bundleId": live.CLASH_ROYALE}
  def size_points(self): return 430.0, 932.0
  def tap_points(self, x, y): self.taps.append((x, y))


class TestSlowFullPathConfirmation(unittest.TestCase):
  def test_correct_rotation_seen_late_confirms_instead_of_stopping(self):
    # 2026-10-15 force9 run: six full-path reads all showed the exact rotation
    # but were 1.1-1.6 s old after perception and were discarded -> false stop.
    clock = types.SimpleNamespace(now=0.0)

    class Source:
      def __init__(self): self.frame_id = 1
      def read_fresh(self):
        self.frame_id += 1
        return types.SimpleNamespace(frame_id=self.frame_id, captured_monotonic=clock.now,
                                     image=np.zeros((1280, 576, 3), np.uint8))

    class Runtime:
      fast_hand_confirmation = False
      def __init__(self): self.calls = 0
      def process(self, captured):
        self.calls += 1
        clock.now += 1.3  # slow perception: frame is 1.3 s old when read
        return live.PerceptionTick(
          captured=captured, info={"time": 11, "cards": list(POST), "elixir": 7},
          state={}, observed_action={}, reward=0.0, detection_count=10,
          perception_ms=1300.0, sar_ms=1.0)
      def set_expected_hand(self, cards): self.expected = list(cards)

    class Feedback:
      def __init__(self): self.calls = []
      def record_executed_action(self, **values): self.calls.append(values); return 3

    runtime, guard, client, feedback = Runtime(), EvidenceGuard(), Client(), Feedback()
    with tempfile.TemporaryDirectory() as directory, \
         mock.patch.object(live.time, "monotonic", side_effect=lambda: clock.now):
      loop = live.ResidentBattleLoop(
        client=client, source=Source(), runtime=runtime, feedback=feedback, guard=guard,
        modal_receipt_sha256="a" * 64, episode_receipt_sha256="b" * 64,
        output_dir=Path(directory), max_actions=1, max_seconds=5, decision_stride=1,
        allow_full_arena=False, minimum_action_interval=0)
      tick = live.PerceptionTick(
        captured=types.SimpleNamespace(frame_id=1, captured_monotonic=0.0,
                                       image=np.zeros((1280, 576, 3), np.uint8)),
        info={"time": 10, "cards": list(PRE), "elixir": 10}, state={}, observed_action={},
        reward=0.0, detection_count=10, perception_ms=1.0, sar_ms=1.0)
      pending = live.PendingAction({"slot": 1, "x": 3, "y": 28, "delay": 0}, "ice-spirit", 1, "c" * 64)
      result = loop._execute(pending, tick, {"frame_id": 1, "timer": 10, "ratio": "2.22"})
    self.assertTrue(result["placement_confirmed"])
    self.assertEqual(runtime.calls, 2)
    self.assertEqual(guard.kinds, ["fresh", "evidence", "evidence"])
    self.assertTrue(all(row["gate"]["frame_id"] for row in result["verification"]))
    self.assertEqual(len(client.taps), 2)
    self.assertEqual(len(feedback.calls), 1)

  def test_no_rotation_still_fails_closed(self):
    class Source:
      def __init__(self): self.frame_id = 1
      def read_fresh(self):
        self.frame_id += 1
        return types.SimpleNamespace(frame_id=self.frame_id, captured_monotonic=time.monotonic(),
                                     image=np.zeros((1280, 576, 3), np.uint8))

    class Runtime:
      fast_hand_confirmation = False
      def process(self, captured):
        return live.PerceptionTick(
          captured=captured, info={"time": 11, "cards": list(PRE), "elixir": 10},
          state={}, observed_action={}, reward=0.0, detection_count=10,
          perception_ms=1.0, sar_ms=1.0)
      def set_expected_hand(self, cards): pass

    with tempfile.TemporaryDirectory() as directory:
      loop = live.ResidentBattleLoop(
        client=Client(), source=Source(), runtime=Runtime(), feedback=None, guard=EvidenceGuard(),
        modal_receipt_sha256="a" * 64, episode_receipt_sha256="b" * 64,
        output_dir=Path(directory), max_actions=1, max_seconds=5, decision_stride=1,
        allow_full_arena=False, minimum_action_interval=0)
      tick = live.PerceptionTick(
        captured=types.SimpleNamespace(frame_id=1, captured_monotonic=time.monotonic(),
                                       image=np.zeros((1280, 576, 3), np.uint8)),
        info={"time": 10, "cards": list(PRE), "elixir": 10}, state={}, observed_action={},
        reward=0.0, detection_count=10, perception_ms=1.0, sar_ms=1.0)
      pending = live.PendingAction({"slot": 1, "x": 3, "y": 28, "delay": 0}, "ice-spirit", 1, "c" * 64)
      with self.assertRaisesRegex(live.LiveGateRejected, "did not confirm"):
        loop._execute(pending, tick, {"frame_id": 1, "timer": 10, "ratio": "2.22"})


def make_loop(directory, runtime, guard, source, **kwargs):
  return live.ResidentBattleLoop(
    client=Client(), source=source, runtime=runtime, feedback=None, guard=guard,
    modal_receipt_sha256="a" * 64, episode_receipt_sha256="b" * 64,
    output_dir=Path(directory), max_actions=1, max_seconds=5, decision_stride=1,
    allow_full_arena=False, minimum_action_interval=0, **kwargs)


class TestEnemyHalfTargeting(unittest.TestCase):
  CARDS = ["skeletons", "hog-rider", "fireball", "the-log", "cannon"]

  def run_candidate(self, slot, y):
    class Guard(EvidenceGuard):
      def result_overlay_score(self, _image): return -1.0

    class Source:
      def read_fresh(self): raise AssertionError("no further frame expected")

    cards = self.CARDS

    class Runtime:
      def append_observation(self, _tick): return types.SimpleNamespace(previous_action=None)
      def suggest(self): return {"slot": slot, "x": 9, "y": y, "delay": 0}

    with tempfile.TemporaryDirectory() as directory:
      loop = make_loop(directory, Runtime(), Guard(), Source())
      executed = []

      def execute(pending, _tick, _gate):
        executed.append(pending)
        loop.actions += 1
        return {"event": "action_executed"}
      loop._execute = mock.Mock(side_effect=execute)
      tick = live.PerceptionTick(
        captured=types.SimpleNamespace(frame_id=1, captured_monotonic=time.monotonic(),
                                       image=np.zeros((1280, 576, 3), np.uint8)),
        info={"time": 30, "cards": list(cards), "elixir": 10}, state={}, observed_action={},
        reward=0.0, detection_count=10, perception_ms=1.0, sar_ms=1.0)
      try:
        loop.run(tick)
      except AssertionError:
        pass
      row = json.loads(loop.events_path.read_text().splitlines()[0])
    return row, executed

  def test_fireball_may_target_enemy_half(self):
    row, executed = self.run_candidate(slot=2, y=8)
    self.assertNotIn("candidate_rejected", row)
    self.assertEqual(executed[0].card, "fireball")

  def test_log_troops_and_buildings_keep_own_half_rule(self):
    for slot, card in ((3, "the-log"), (1, "hog-rider"), (4, "cannon")):
      with self.subTest(card=card):
        row, executed = self.run_candidate(slot=slot, y=8)
        self.assertEqual(row["candidate_rejected"], "outside_configured_own_half")
        self.assertEqual(executed, [])

  def test_execute_rechecks_card_identity_for_the_exemption(self):
    with tempfile.TemporaryDirectory() as directory:
      loop = make_loop(directory, None, None, None)
      tick = live.PerceptionTick(
        captured=types.SimpleNamespace(frame_id=1, captured_monotonic=time.monotonic(),
                                       image=np.zeros((1280, 576, 3), np.uint8)),
        info={"time": 30, "cards": list(self.CARDS), "elixir": 10}, state={}, observed_action={},
        reward=0.0, detection_count=1, perception_ms=1.0, sar_ms=1.0)
      log = live.PendingAction({"slot": 3, "x": 9, "y": 8, "delay": 0}, "the-log", 2, "c" * 64)
      with self.assertRaisesRegex(live.LiveGateRejected, "our half|clear the river"):
        loop._execute(log, tick, {"ratio": "2.22"})
      spoofed = live.PendingAction({"slot": 3, "x": 9, "y": 8, "delay": 0}, "fireball", 4, "c" * 64)
      with self.assertRaisesRegex(live.LiveGateRejected, "selected slot changed"):
        loop._execute(spoofed, tick, {"ratio": "2.22"})
      self.assertEqual(loop.client.taps, [])


class TestStaleFramesInHistory(unittest.TestCase):
  def run_loop(self, include):
    clock = types.SimpleNamespace(now=100.0)

    class Guard(EvidenceGuard):
      def result_overlay_score(self, _image): return -1.0

    class Source:
      def __init__(self): self.frame_id = 1
      def read_fresh(self):
        self.frame_id += 1
        if self.frame_id > 3:
          raise TimeoutError("end of test frames")
        return types.SimpleNamespace(frame_id=self.frame_id, captured_monotonic=clock.now,
                                     image=np.zeros((1280, 576, 3), np.uint8))

    class Runtime:
      def __init__(self): self.appended, self.suggested = [], 0
      def process(self, captured):
        clock.now += 1.4  # too slow to act on
        return live.PerceptionTick(
          captured=captured, info={"time": 30 + captured.frame_id, "cards": ["a"] * 5, "elixir": 5},
          state={}, observed_action={}, reward=0.0, detection_count=10,
          perception_ms=1400.0, sar_ms=1.0)
      def append_observation(self, tick):
        self.appended.append(tick.captured.frame_id)
        return types.SimpleNamespace(previous_action=None)
      def suggest(self):
        self.suggested += 1
        return None

    runtime, guard = Runtime(), Guard()
    with tempfile.TemporaryDirectory() as directory, \
         mock.patch.object(live.time, "monotonic", side_effect=lambda: clock.now):
      loop = make_loop(directory, runtime, guard, Source(), history_include_stale_frames=include)
      with self.assertRaises(TimeoutError):
        loop.run(None)
      rows = [json.loads(line) for line in loop.events_path.read_text().splitlines()]
    return runtime, guard, rows

  def test_default_keeps_old_behaviour_but_logs_timer_and_capture(self):
    runtime, guard, rows = self.run_loop(False)
    self.assertEqual(runtime.appended, [])
    self.assertEqual(guard.kinds, [])
    self.assertEqual([row["event"] for row in rows], ["frame_skipped", "frame_skipped"])
    self.assertEqual([row["game_time"] for row in rows], [32, 33])
    self.assertTrue(all(row["captured_at"] for row in rows))

  def test_opt_in_appends_observation_without_suggesting(self):
    runtime, guard, rows = self.run_loop(True)
    self.assertEqual(runtime.appended, [2, 3])
    self.assertEqual(runtime.suggested, 0)
    self.assertEqual(guard.kinds, ["evidence", "evidence"])
    self.assertEqual([row["event"] for row in rows], ["observation_only", "observation_only"])
    self.assertTrue(all(row["appended_to_history"] for row in rows))


class TestTimerSchedule(unittest.TestCase):
  def test_never_mispredicts_within_jitter_bound(self):
    rng = np.random.default_rng(20261107)
    for trial in range(200):
      schedule = timer_schedule.TimerSchedule()
      theta = rng.uniform(-50, 50)
      capture = rng.uniform(0, 1000)
      for _ in range(60):
        capture += rng.uniform(.2, .9)
        observed = capture + rng.uniform(-.1, .1)  # display/arrival jitter < bound
        truth = int(np.floor(observed - theta))
        predicted = schedule.predict(capture)
        if predicted is None:
          schedule.observe(capture, truth)
        else:
          # A prediction may differ from a jittered read only at the boundary
          # the margin was meant to exclude; with jitter inside the bound it
          # must equal the value implied by the true display time.
          self.assertEqual(predicted, int(np.floor(capture - theta)), (trial, capture))

  def test_forces_ocr_after_max_interval_and_skips_some_frames(self):
    schedule = timer_schedule.TimerSchedule(max_interval=2.0)
    theta = .37
    predicted = ocr = 0
    capture = 100.0
    while capture < 160.0:
      value = schedule.predict(capture)
      if value is None:
        ocr += 1
        schedule.observe(capture, int(np.floor(capture - theta)))
      else:
        predicted += 1
        self.assertEqual(value, int(np.floor(capture - theta)))
      capture += .35
    self.assertGreater(predicted, 0)
    self.assertGreater(ocr, 60 / 2.0 - 1)   # at least one real read per 2 s
    self.assertIsNone(schedule.predict(schedule.reads[-1][0] + 2.01))

  def test_contradiction_and_backwards_clock_reset(self):
    schedule = timer_schedule.TimerSchedule()
    schedule.observe(10.0, 5)
    schedule.observe(11.0, 6)
    schedule.observe(11.5, 40)          # impossible jump: interval resets
    self.assertEqual(schedule.contradictions, 1)
    self.assertEqual(list(schedule.reads), [(11.5, 40)])
    schedule.observe(5.0, 1)            # capture clock went backwards
    self.assertEqual(list(schedule.reads), [(5.0, 1)])
    self.assertIsNone(timer_schedule.TimerSchedule().predict(1.0))


class TestTimerScheduleRuntimeWiring(unittest.TestCase):
  def make_runtime(self, values):
    runtime = live.LiveModelRuntime(
      source_root=Path("."), checkpoint_root=Path("."), paddleocr_root=Path("."),
      policy_dir=Path("."), policy_epoch=3, rtg=3.0, torch_device="cpu",
      decision_stride=1, timer_ocr_schedule=True)
    calls = []

    def part1(img, pil=False, show=False):
      calls.append(img)
      return values(len(calls))
    runtime.sar = types.SimpleNamespace(visual_fusion=types.SimpleNamespace(
      ocr=types.SimpleNamespace(process_part1=part1)))
    runtime._install_timer_schedule()
    return runtime, calls

  def test_ocr_outside_process_and_prediction_inside(self):
    # call 1: verification read; captures 100.05/100.6 show 10, 101.1 shows 11
    runtime, calls = self.make_runtime(lambda n: 10 if n <= 3 else 11)
    runtime.timer_schedule = timer_schedule.TimerSchedule(jitter=.05, margin=.05)
    ocr = runtime.sar.visual_fusion.ocr
    self.assertEqual(ocr.process_part1("verification"), 10)   # no capture context: real OCR
    for capture in (100.05, 100.6, 101.1):
      runtime._timer_capture = capture
      ocr.process_part1("frame")
    runtime._timer_capture = 101.3
    value = ocr.process_part1("frame")
    runtime._timer_capture = None
    self.assertEqual(runtime.last_timer_source, "clock_predicted")
    self.assertEqual(value, 11)
    self.assertEqual(runtime.timer_schedule_stats["ocr"] + runtime.timer_schedule_stats["clock_predicted"], 4)
    self.assertEqual(len(calls), 1 + runtime.timer_schedule_stats["ocr"])

  def test_unreadable_ocr_is_not_observed(self):
    runtime, _calls = self.make_runtime(lambda n: float("inf"))
    runtime._timer_capture = 50.0
    self.assertEqual(runtime.sar.visual_fusion.ocr.process_part1("frame"), float("inf"))
    self.assertEqual(len(runtime.timer_schedule.reads), 0)

  def test_guard_never_receives_predicted_timer(self):
    self.assertIsNone(live._guard_timer({"time": 33}, "clock_predicted"))
    self.assertEqual(live._guard_timer({"time": 33}, "ocr"), 33)
    self.assertIsNone(live._guard_timer({"time": float("inf")}, "ocr"))

    class Guard(EvidenceGuard):
      def __init__(self): super().__init__(); self.timers = []
      def validate(self, captured, timer):
        self.timers.append(timer)
        return super().validate(captured, timer)
      def result_overlay_score(self, _image): return -1.0

    class Source:
      def read_fresh(self): raise TimeoutError("done")

    class Runtime:
      def append_observation(self, _tick): return types.SimpleNamespace(previous_action=None)
      def suggest(self): return None

    guard = Guard()
    with tempfile.TemporaryDirectory() as directory:
      loop = make_loop(directory, Runtime(), guard, Source())
      tick = live.PerceptionTick(
        captured=types.SimpleNamespace(frame_id=1, captured_monotonic=time.monotonic(),
                                       image=np.zeros((1280, 576, 3), np.uint8)),
        info={"time": 33, "cards": ["a"] * 5, "elixir": 5}, state={}, observed_action={},
        reward=0.0, detection_count=10, perception_ms=1.0, sar_ms=1.0,
        timer_source="clock_predicted")
      with self.assertRaises(TimeoutError):
        loop.run(tick)
      row = json.loads(loop.events_path.read_text().splitlines()[0])
    self.assertEqual(guard.timers, [None])
    self.assertEqual(row["timer_source"], "clock_predicted")
    self.assertEqual(row["game_time"], 33)


class TestPerceptionTelemetry(unittest.TestCase):
  def test_stage_timers_measure_without_changing_results(self):
    runtime = live.LiveModelRuntime(
      source_root=Path("."), checkpoint_root=Path("."), paddleocr_root=Path("."),
      policy_dir=Path("."), policy_epoch=3, rtg=3.0, torch_device="cpu", decision_stride=1)
    ocr = types.SimpleNamespace(process_part1=lambda img, pil=False: 42,
                                process_part3_elixir=lambda img, pil=False: 7)
    runtime.sar = types.SimpleNamespace(visual_fusion=types.SimpleNamespace(
      ocr=ocr, yolo=types.SimpleNamespace(infer=lambda part, pil=False: "arena"),
      classifier=types.SimpleNamespace(process_part3=lambda part, pil=False: ["c"] * 5)))
    runtime._install_stage_timers()
    vf = runtime.sar.visual_fusion
    self.assertEqual((vf.ocr.process_part1("x"), vf.yolo.infer("x"), vf.classifier.process_part3("x"),
                      vf.ocr.process_part3_elixir("x")), (42, "arena", ["c"] * 5, 7))
    self.assertEqual(set(runtime.last_stage_ms), {"timer_ocr", "yolo", "cards", "elixir"})
    telemetry = live._perception_telemetry(runtime)
    self.assertEqual(set(telemetry["perception_stages_ms"]), set(runtime.last_stage_ms))
    self.assertIsNone(live._perception_telemetry(object())["perception_stages_ms"])


class TestArgumentsAndDefaults(unittest.TestCase):
  def test_new_options_default_off_and_constants(self):
    args = live.parse_args([])
    self.assertFalse(args.history_include_stale_frames)
    self.assertEqual(live.ENEMY_HALF_TARGET_CARDS, frozenset({"fireball"}))
    self.assertEqual(live.MAX_FRAME_AGE_SECONDS, 1.0)
    self.assertEqual(live.MAX_TIMER, 300)
    self.assertEqual(live.parse_args(["--max-seconds", "360"]).max_seconds, 360.0)
    with self.assertRaises(ValueError):
      live.parse_args(["--max-seconds", "361"])
    self.assertEqual(live._finite_timer(300), 300)
    self.assertIsNone(live._finite_timer(301))
    args = live.parse_args(["--history-include-stale-frames", "--timer-ocr-schedule"])
    self.assertTrue(args.history_include_stale_frames and args.timer_ocr_schedule)
    self.assertFalse(live.parse_args([]).timer_ocr_schedule)
    self.assertEqual(live.parse_args([]).max_predicted_delay, 2)
    self.assertEqual(live.parse_args(["--max-predicted-delay", "8"]).max_predicted_delay, 8)
    for bad in ("9", "-1"):
      with self.assertRaises(SystemExit):
        live.parse_args(["--max-predicted-delay", bad])
    with tempfile.TemporaryDirectory() as directory:
      with self.assertRaises(ValueError):
        make_loop(directory, None, None, None, max_predicted_delay=9)

  def test_delay_bound_option_controls_candidate_rejection(self):
    class Guard(EvidenceGuard):
      def result_overlay_score(self, _image): return -1.0

    class Source:
      def read_fresh(self): raise AssertionError("no further frame expected")

    class Runtime:
      def append_observation(self, _tick): return types.SimpleNamespace(previous_action=None)
      def suggest(self): return {"slot": 1, "x": 9, "y": 24, "delay": 6}

    for bound, rejected in ((2, True), (8, False)):
      with self.subTest(bound=bound), tempfile.TemporaryDirectory() as directory:
        loop = make_loop(directory, Runtime(), Guard(), Source(), max_predicted_delay=bound)
        loop._execute = mock.Mock(side_effect=lambda *_a: setattr(loop, "actions", 1) or {})
        tick = live.PerceptionTick(
          captured=types.SimpleNamespace(frame_id=1, captured_monotonic=time.monotonic(),
                                         image=np.zeros((1280, 576, 3), np.uint8)),
          info={"time": 30, "cards": ["skeletons", "musketeer", "fireball", "the-log", "cannon"],
                "elixir": 10}, state={}, observed_action={}, reward=0.0, detection_count=10,
          perception_ms=1.0, sar_ms=1.0)
        try:
          loop.run(tick)
        except AssertionError:
          pass
        row = json.loads(loop.events_path.read_text().splitlines()[0])
        self.assertEqual(row.get("candidate_rejected") == "delay_above_live_bound", rejected)


if __name__ == "__main__":
  unittest.main()
