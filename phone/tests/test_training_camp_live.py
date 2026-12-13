import importlib.util
import json
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ios/training_camp_live.py"
SPEC = importlib.util.spec_from_file_location("training_camp_live", SCRIPT)
live = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = live
SPEC.loader.exec_module(live)


class FakeClient:
  def __init__(self, frames=None):
    self.frames = list(frames or [np.zeros((2796, 1290, 3), np.uint8)])
    self.index = 0
    self.taps = []

  def active_app(self):
    return {"bundleId": live.CLASH_ROYALE}

  def screenshot(self):
    frame = self.frames[min(self.index, len(self.frames) - 1)]
    self.index += 1
    return frame.copy()

  def size_points(self):
    return 430.0, 932.0

  def tap_points(self, x, y):
    self.taps.append((x, y))


class SequenceClassifier:
  def __init__(self, values, modal_proof_path=None):
    self.values = list(values)
    self.index = 0
    self.modal_proof_path = modal_proof_path

  def classify(self, _frame):
    value = self.values[min(self.index, len(self.values) - 1)]
    self.index += 1
    if value is live.NavState.MODAL:
      scores = {"training_text": .999, "ok_button": .999, "modal": .999}
    else:
      scores = {"verified": .999}
    return live.NavigationMatch(value, scores)


class Captured:
  def __init__(self, frame_id=1, image=None):
    self.frame_id = frame_id
    self.image = image if image is not None else np.full((1280, 576, 3), frame_id, np.uint8)
    self.captured_monotonic = time.monotonic()
    self.capture_ms = 0.0


class TestVerifiedNavigation(unittest.TestCase):
  def test_real_proofs_classify_only_the_three_reviewed_states(self):
    classifier = live.NavigationClassifier(
      live.DEFAULT_HOME_PROOF, live.DEFAULT_MENU_PROOF, live.DEFAULT_MODAL_PROOF
    )
    for state in (live.NavState.HOME, live.NavState.MENU, live.NavState.MODAL):
      with self.subTest(state=state):
        image = cv2.imread(str(classifier.paths[state]))
        self.assertEqual(classifier.classify(image).state, state)

  def test_home_classifier_ignores_dynamic_chest_and_central_art(self):
    classifier = live.NavigationClassifier(
      live.DEFAULT_HOME_PROOF, live.DEFAULT_MENU_PROOF, live.DEFAULT_MODAL_PROOF
    )
    image = cv2.imread(str(classifier.paths[live.NavState.HOME]))
    height, width = image.shape[:2]
    # Simulate the parts of the ladder home that changed after the prior
    # Training Camp match.  The menu, Battle button, and selected tab remain.
    image[int(.20 * height):int(.74 * height), :int(.84 * width)] = 0
    image[int(.68 * height):int(.75 * height), int(.20 * width):int(.75 * width)] = 0
    self.assertEqual(classifier.classify(image).state, live.NavState.HOME)

  def test_home_without_event_bar_is_recognised_only_inside_the_narrow_band(self):
    # 2026-11-13: the event bar under "Battle" is gone and the label sits 1.3 % of the height lower.
    classifier = live.NavigationClassifier(
      live.DEFAULT_HOME_PROOF, live.DEFAULT_MENU_PROOF, live.DEFAULT_MODAL_PROOF
    )
    image = cv2.imread(str(live.TEST_OUT / "nav_proofs_20261113/home_no_event_bar_20261113.png"))
    match = classifier.classify(image)
    self.assertEqual(match.state, live.NavState.HOME)
    self.assertGreaterEqual(match.scores["battle_button"], .97)
    height, width = image.shape[:2]
    # the label is still required: without it the screen is not the home screen
    blank = image.copy()
    blank[int(.76 * height):int(.83 * height), int(.40 * width):int(.70 * width)] = 0
    self.assertEqual(classifier.classify(blank).state, live.NavState.UNKNOWN)
    # a label that sits further down than the band allows is rejected
    moved = image.copy()
    shift = int(.03 * height)
    moved[int(.74 * height) + shift:int(.86 * height) + shift] = image[int(.74 * height):int(.86 * height)]
    self.assertLess(classifier.classify(moved).scores.get("home.battle_button", 1.0), .97)
    # the helper refuses bands wider than 3 % and mismatched frames
    proof = classifier.proofs[live.NavState.HOME]
    self.assertEqual(live._score_crop_lower_band(image, proof, (.45, .66, .765, .805), 0.05), -1.0)
    self.assertEqual(live._score_crop_lower_band(image[:100], proof, (.45, .66, .765, .805), 0.02), -1.0)
    self.assertLessEqual(live.HOME_BATTLE_LABEL_MAX_DOWN, 0.02)

  def test_old_and_new_menu_proofs_accept_each_other(self):
    current_menu = live.TEST_OUT / (
      "training_camp_base_v13_20261011/navigation/navigation_01_unknown.png"
    )
    for proof in (live.DEFAULT_MENU_PROOF, current_menu):
      classifier = live.NavigationClassifier(
        live.DEFAULT_HOME_PROOF, proof, live.DEFAULT_MODAL_PROOF
      )
      for screenshot in (live.DEFAULT_MENU_PROOF, current_menu):
        with self.subTest(proof=proof.name, screenshot=screenshot.name):
          match = classifier.classify(cv2.imread(str(screenshot)))
          self.assertEqual(match.state, live.NavState.MENU)
          self.assertGreaterEqual(min(match.scores.values()), .98)

  def test_menu_classifier_ignores_background_and_account_button(self):
    classifier = live.NavigationClassifier(
      live.DEFAULT_HOME_PROOF, live.DEFAULT_MENU_PROOF, live.DEFAULT_MODAL_PROOF
    )
    image = cv2.imread(str(live.DEFAULT_MENU_PROOF))
    height, width = image.shape[:2]
    image[:, :int(.37 * width)] = 0
    image[:, int(.83 * width):] = 0
    image[int(.64 * height):] = 0
    self.assertEqual(classifier.classify(image).state, live.NavState.MENU)

  def test_missing_training_row_rejects_menu_and_reports_all_crop_scores(self):
    classifier = live.NavigationClassifier(
      live.DEFAULT_HOME_PROOF, live.DEFAULT_MENU_PROOF, live.DEFAULT_MODAL_PROOF
    )
    image = cv2.imread(str(live.DEFAULT_MENU_PROOF))
    height, width = image.shape[:2]
    image[int(.29 * height):int(.37 * height), int(.38 * width):int(.81 * width)] = 0
    match = classifier.classify(image)
    self.assertEqual(match.state, live.NavState.UNKNOWN)
    self.assertLess(match.scores["menu.training_row"], .98)
    self.assertEqual(
      set(match.scores),
      {
        "best_modal", "best_menu", "best_home", "modal.training_text",
        "modal.ok_button", "modal.modal", "menu.training_row", "menu.menu_panel",
        "home.menu_button", "home.battle_button", "home.battle_tab",
      },
    )

  def test_menu_classifier_rejects_home_modal_and_battle_frames(self):
    for proof in (
      live.DEFAULT_MENU_PROOF,
      live.TEST_OUT / "training_camp_base_v13_20261011/navigation/navigation_01_unknown.png",
    ):
      classifier = live.NavigationClassifier(
        live.DEFAULT_HOME_PROOF, proof, live.DEFAULT_MODAL_PROOF
      )
      for screenshot in (
        live.DEFAULT_HOME_PROOF, live.DEFAULT_MODAL_PROOF,
        live.DEFAULT_WARMUP_IMAGE, live.DEFAULT_RESULT_PROOF,
      ):
        with self.subTest(proof=proof.name, screenshot=screenshot.name):
          match = classifier.classify(cv2.imread(str(screenshot)))
          self.assertNotEqual(match.state, live.NavState.MENU)

  def test_fixed_graph_reaches_modal_with_only_two_known_taps(self):
    with tempfile.TemporaryDirectory() as directory:
      client = FakeClient()
      classifier = SequenceClassifier([
        live.NavState.HOME, live.NavState.MENU, live.NavState.MODAL,
      ])
      navigator = live.NavigationController(
        client, classifier, Path(directory), sleep=lambda _seconds: None
      )
      _frame, match = navigator.reach_modal(allow_input=True)
      self.assertIs(match.state, live.NavState.MODAL)
      self.assertEqual(len(client.taps), 2)
      width, height = client.size_points()
      self.assertEqual(client.taps[0], (
        live.HOME_TO_MENU[0] * (width - 1), live.HOME_TO_MENU[1] * (height - 1)
      ))
      self.assertEqual(client.taps[1], (
        live.MENU_TO_TRAINING[0] * (width - 1), live.MENU_TO_TRAINING[1] * (height - 1)
      ))

  def test_unknown_screen_fails_without_input(self):
    with tempfile.TemporaryDirectory() as directory:
      client = FakeClient()
      navigator = live.NavigationController(
        client, SequenceClassifier([live.NavState.UNKNOWN]), Path(directory),
        sleep=lambda _seconds: None,
      )
      with self.assertRaisesRegex(live.LiveGateRejected, "unrecognized"):
        navigator.reach_modal(allow_input=True)
      self.assertEqual(client.taps, [])

  def test_modal_entry_is_one_fixed_tap_and_writes_bound_receipt(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      frame = np.full((100, 50, 3), 7, np.uint8)
      proof = root / "proof.png"
      cv2.imwrite(str(proof), frame)
      client = FakeClient([frame, frame])
      classifier = SequenceClassifier([live.NavState.MODAL], modal_proof_path=proof)
      navigator = live.NavigationController(
        client, classifier, root / "nav", sleep=lambda _seconds: None
      )
      receipt_path = navigator.enter_match(
        frame,
        live.NavigationMatch(live.NavState.MODAL, {
          "training_text": .999, "ok_button": .999, "modal": .999,
        }),
        root / "receipt",
        allow_input=True,
      )
      receipt = json.loads(receipt_path.read_text())
      self.assertEqual(receipt["schema"], live.MODAL_RECEIPT_SCHEMA)
      self.assertEqual(receipt["tap_relative"], list(live.MODAL_TO_MATCH))
      self.assertEqual(len(client.taps), 1)
      for name in ("before", "after", "proof"):
        self.assertTrue((root / "receipt" / receipt[f"{name}_file"]).is_file())
        self.assertRegex(receipt[f"{name}_sha256"], r"^[0-9a-f]{64}$")


class TestTrainerStartupGate(unittest.TestCase):
  def test_battle_top_left_fallback_accepts_mixed_case_trainer(self):
    frame = np.zeros((100, 50, 3), np.uint8)
    calls = []

    def ocr(crop, pil=False):
      del pil
      calls.append(crop.shape)
      if crop.shape[0] <= 10:
        return [[[[0, 0]], ("TRaiNeR CHeddaR Il", .849)]]
      return []

    result = live.recognize_trainer_startup(frame, ocr)
    self.assertTrue(result["matched"])
    self.assertEqual(len(calls), 2)
    self.assertLessEqual(calls[1][0], 10)

  def test_confirmation_reads_exactly_two_frames_and_maps_both_field_names(self):
    class Source:
      def __init__(self): self.calls = 0
      def read_fresh(self):
        self.calls += 1
        return Captured(self.calls, np.zeros((100, 50, 3), np.uint8))

    class OCR:
      def __call__(self, _crop, pil=False):
        del pil
        return [[[[0, 0]], ("Trainer Cheddar II", .95)]]

    runtime = mock.Mock()
    runtime.sar.visual_fusion.ocr = OCR()
    source = Source()
    with tempfile.TemporaryDirectory() as directory:
      _capture, confirmation = live.confirm_trainer_once(
        source, runtime, Path(directory)
      )
      self.assertEqual(source.calls, 2)
      self.assertEqual(confirmation["confirmation_frames"], 2)
      self.assertEqual(confirmation["trainer_evidence_streak"], 2)
      self.assertEqual(confirmation["startup_frames_scanned"], 2)

  def test_confirmation_skips_intro_frame_then_requires_two_matches(self):
    class Source:
      def __init__(self): self.calls = 0
      def read_fresh(self):
        self.calls += 1
        return Captured(self.calls, np.full((100, 50, 3), self.calls, np.uint8))

    class OCR:
      def __init__(self): self.calls = 0
      def __call__(self, _crop, pil=False):
        del pil
        self.calls += 1
        # recognize_trainer_startup tries two crops on a miss, so the first
        # source frame consumes calls 1-2; the next two match immediately.
        if self.calls <= 2:
          return []
        return [[[[0, 0]], ("Trainer Cheddar II", .95)]]

    runtime = mock.Mock()
    runtime.sar.visual_fusion.ocr = OCR()
    source = Source()
    with tempfile.TemporaryDirectory() as directory:
      _capture, confirmation = live.confirm_trainer_once(
        source, runtime, Path(directory), retry_delay=0
      )
      self.assertEqual(source.calls, 3)
      self.assertEqual(confirmation["startup_frames_scanned"], 3)
      self.assertTrue((Path(directory) / "trainer_ocr_1.png").is_file())
      self.assertTrue((Path(directory) / "trainer_ocr_2.png").is_file())


class TestBattleContinuityGuard(unittest.TestCase):
  def test_frame_age_budget_remains_bounded_and_default_unchanged(self):
    baseline = np.zeros((1398, 645, 3), np.uint8)
    default = live.BattleContinuityGuard(baseline, "2.16", None)
    bounded = live.BattleContinuityGuard(
      baseline, "2.16", None, max_frame_age_seconds=1.5
    )
    self.assertEqual(default.max_frame_age_seconds, 1.0)
    self.assertEqual(bounded.max_frame_age_seconds, 1.5)
    for invalid in (0, .1, 2.01, float("nan"), float("inf")):
      with self.assertRaises(ValueError):
        live.BattleContinuityGuard(
          baseline, "2.16", None, max_frame_age_seconds=invalid
        )
      with self.assertRaises(ValueError):
        live.parse_args(["--max-frame-age-seconds", str(invalid)])

  def test_full_resolution_result_proof_is_scaled_to_mjpeg(self):
    baseline = np.zeros((1398, 645, 3), np.uint8)
    result_full = np.zeros((2796, 1290, 3), np.uint8)
    # Give the result crop non-constant detail so normalized correlation is
    # well-defined after the 50% WDA MJPEG resize.
    cv2.line(result_full, (322, 2000), (968, 2300), (255, 255, 255), 20)
    guard = live.BattleContinuityGuard(baseline, "2.16", result_full)
    result_stream = cv2.resize(result_full, (645, 1398), interpolation=cv2.INTER_AREA)
    self.assertEqual(guard.result_proof.shape, baseline.shape)
    self.assertGreater(guard.result_overlay_score(result_stream), .99)


class TestHistoryAndReceiptBinding(unittest.TestCase):
  def test_keyword_callback_adapter_calls_dict_only_aligner_api(self):
    class DictOnlyAligner:
      def __init__(self): self.values = []
      def record_executed_action(self, action):
        self.values.append(action)
        return 4

    aligner = DictOnlyAligner()
    adapter = live.ActualActionFeedback(aligner)
    index = adapter.record_executed_action(card_id=2, xy=[3, 28], offset=0)
    self.assertEqual(index, 4)
    self.assertEqual(aligner.values, [{"card_id": 2, "xy": [3, 28], "offset": 0}])

  def test_trainer_event_maps_shadow_streak_and_producer_confirmation(self):
    with tempfile.TemporaryDirectory() as directory:
      evidence = Path(directory) / "ready.png"
      cv2.imwrite(str(evidence), np.ones((20, 10, 3), np.uint8))
      info = {
        "time": 9,
        "cards": ["next", "cannon", "ice-spirit", "the-log", "skeletons"],
        "elixir": 10,
      }
      tick = mock.Mock(info=info, captured=Captured(image=np.ones((1280, 576, 3), np.uint8)))
      event = live._build_trainer_event(
        confirmation={
          "confirmation_frames": 2,
          "trainer_evidence_streak": 2,
          "trainer_records": [
            {"text": "Trainer Cheddar II", "confidence": .9},
            {"text": "TRaiNeR CHeddaR Il", "confidence": .85},
          ],
        },
        tick=tick,
        modal_receipt_sha256="a" * 64,
        evidence_path=evidence,
      )
      self.assertEqual(event["confirmation_frames"], 2)
      self.assertEqual(event["trainer_evidence_streak"], 2)
      self.assertEqual(event["training_receipt_sha256"], "a" * 64)

  def test_live_suggestion_is_bound_to_the_final_episode_receipt_hash(self):
    loop = live.ResidentBattleLoop(
      client=None, source=None, runtime=None, feedback=None, guard=None,
      modal_receipt_sha256="a" * 64,
      episode_receipt_sha256="b" * 64,
      output_dir=Path("/tmp/not-used"), max_actions=1, max_seconds=5,
      decision_stride=1, allow_full_arena=False,
    )
    tick = mock.Mock(captured=Captured(7), info={"time": 9})
    event = loop._suggestion_event(
      tick, {"slot": 2, "x": 3, "y": 28, "delay": 0}, "ice-spirit", 1
    )
    self.assertEqual(event["episode_receipt_sha256"], "b" * 64)
    self.assertEqual(event["modal_receipt_sha256"], "a" * 64)
    self.assertRegex(event["suggestion_id"], r"^[0-9a-f]{64}$")


class TestResidentSchedulingAndTelemetry(unittest.TestCase):
  def test_positive_delay_inside_bound_executes_immediately_on_source_state(self):
    class Guard:
      def validate(self, captured, timer):
        return {"frame_id": captured.frame_id, "timer": timer, "ratio": "2.16"}
      def result_overlay_score(self, _image): return -1.0

    class Source:
      def __init__(self): self.frame_id = 1
      def read_fresh(self):
        self.frame_id += 1
        return Captured(self.frame_id)

    class Alignment:
      previous_action = {"xy": None, "card_id": 0}

    class Runtime:
      def __init__(self):
        self.suggest_calls = 0
      def append_observation(self, _tick): return Alignment()
      def suggest(self):
        self.suggest_calls += 1
        return {"slot": 1, "x": 8, "y": 17, "delay": 1}
      def process(self, captured):
        return live.PerceptionTick(
          captured=captured,
          info={
            "time": 9,
            "cards": ["ice-spirit", "hog-rider", "cannon", "the-log", "skeletons"],
            "elixir": 10,
          },
          state={}, observed_action={}, reward=0.0, detection_count=10,
          perception_ms=1.0, sar_ms=1.0,
        )

    runtime = Runtime()
    executed_frame_ids = []
    with tempfile.TemporaryDirectory() as directory:
      loop = live.ResidentBattleLoop(
        client=FakeClient(), source=Source(), runtime=runtime, feedback=None,
        guard=Guard(), modal_receipt_sha256="a" * 64,
        episode_receipt_sha256="b" * 64, output_dir=Path(directory),
        max_actions=1, max_seconds=5, decision_stride=1,
        allow_full_arena=False, minimum_action_interval=0,
      )

      def execute(_pending, _tick, _gate):
        executed_frame_ids.append(_tick.captured.frame_id)
        loop.actions += 1
        return {"event": "action_executed"}

      loop._execute = mock.Mock(side_effect=execute)
      initial = runtime.process(Captured(1))
      result = loop.run(initial)
      row = json.loads(loop.events_path.read_text().splitlines()[0])

    self.assertEqual(result["actions"], 1)
    self.assertEqual(result["stop_reason"], "max_actions")
    self.assertEqual(runtime.suggest_calls, 1)
    self.assertEqual(executed_frame_ids, [1])
    loop._execute.assert_called_once()
    self.assertGreaterEqual(row["policy_ms"], 0.0)
    self.assertGreaterEqual(row["decision_age_after_policy_ms"], 0.0)
    self.assertLessEqual(row["captured_at"], row["decision_at"])
    self.assertEqual(row["suggestion"]["frame_id"], row["frame_id"])
    self.assertEqual(row["suggestion"]["game_time"], row["game_time"])

  def test_cooldown_drops_candidate_and_reinfers_next_state(self):
    class Guard:
      def validate(self, captured, timer):
        return {"frame_id": captured.frame_id, "timer": timer, "ratio": "2.16"}
      def result_overlay_score(self, _image): return -1.0

    class Source:
      def __init__(self): self.frame_id = 1
      def read_fresh(self):
        self.frame_id += 1
        return Captured(self.frame_id)

    class Alignment:
      previous_action = {"xy": None, "card_id": 0}

    class Runtime:
      def __init__(self):
        self.suggest_calls = 0
        self.loop = None
      def append_observation(self, _tick): return Alignment()
      def suggest(self):
        self.suggest_calls += 1
        if self.suggest_calls == 1:
          return {"slot": 1, "x": 2, "y": 17, "delay": 0}
        # Simulate the real minimum interval expiring before the next fresh
        # state.  The next inference deliberately recommends another action.
        self.loop.last_action_monotonic = -float("inf")
        return {"slot": 2, "x": 15, "y": 20, "delay": 0}
      def process(self, captured):
        return live.PerceptionTick(
          captured=captured,
          info={
            "time": 9,
            "cards": ["ice-spirit", "hog-rider", "cannon", "the-log", "skeletons"],
            "elixir": 10,
          },
          state={}, observed_action={}, reward=0.0, detection_count=10,
          perception_ms=1.0, sar_ms=1.0,
        )

    runtime = Runtime()
    executed = []
    with tempfile.TemporaryDirectory() as directory:
      output_dir = Path(directory)
      loop = live.ResidentBattleLoop(
        client=FakeClient(), source=Source(), runtime=runtime, feedback=None,
        guard=Guard(), modal_receipt_sha256="a" * 64,
        episode_receipt_sha256="b" * 64, output_dir=output_dir,
        max_actions=1, max_seconds=5, decision_stride=1,
        allow_full_arena=False, minimum_action_interval=60,
      )
      runtime.loop = loop
      loop.last_action_monotonic = time.monotonic()

      def execute(candidate, tick, _gate):
        executed.append((dict(candidate.action), tick.captured.frame_id))
        loop.actions += 1
        return {"event": "action_executed"}

      loop._execute = mock.Mock(side_effect=execute)
      result = loop.run(runtime.process(Captured(1)))
      rows = [json.loads(line) for line in loop.events_path.read_text().splitlines()]

    self.assertEqual(result["actions"], 1)
    self.assertEqual(runtime.suggest_calls, 2)
    self.assertEqual(executed, [({"slot": 2, "x": 15, "y": 20, "delay": 0}, 2)])
    self.assertEqual(rows[0]["candidate_rejected"], "minimum_action_interval")
    self.assertNotIn("execution", rows[0])
    self.assertNotIn("pending_action", rows[0])

  def test_opponent_telemetry_distinguishes_raw_boxes_from_policy_units(self):
    labels = types.ModuleType("katacr.constants.label_list")
    labels.idx2unit = {3: "queen-tower", 72: "hog-rider"}
    constants = types.ModuleType("katacr.constants")

    class Arena:
      def get_data(self):
        return np.asarray([
          [0, 0, 10, 10, 41, .95, 3, 1],
          [1, 2, 11, 12, 42, .87, 72, 1],
        ], np.float32)

    state = {
      "unit_infos": [
        {"cls": 3, "bel": 1, "xy": np.asarray([4.0, 2.0])},
        {"cls": 72, "bel": 1, "xy": np.asarray([5.5, 10.25])},
      ],
    }
    with mock.patch.dict(sys.modules, {
      "katacr.constants": constants,
      "katacr.constants.label_list": labels,
    }):
      raw, fused = live._arena_perception_summary({"arena": Arena()}, state)

    self.assertEqual(raw[1]["name"], "hog-rider")
    self.assertEqual(raw[1]["track_id"], 42)
    self.assertEqual(fused[1]["side"], "opponent")
    self.assertEqual(fused[1]["xy_cell"], [5.5, 10.25])
    self.assertTrue(raw[0]["is_tower"])
    self.assertFalse(raw[1]["is_tower"])

  def test_opponent_changes_count_multiple_units_and_do_not_invent_startup_plays(self):
    loop = live.ResidentBattleLoop(
      client=None, source=None, runtime=None, feedback=None, guard=None,
      modal_receipt_sha256="a" * 64, episode_receipt_sha256="b" * 64,
      output_dir=Path("/tmp/not-used"), max_actions=1, max_seconds=5,
      decision_stride=1, allow_full_arena=False,
    )
    baseline = loop._opponent_unit_changes([{"name": "bat"}, {"name": "bat"}])
    self.assertFalse(baseline["previous_frame_available"])
    self.assertEqual(baseline["added_unit_counts"], {})
    self.assertEqual(baseline["unit_counts"], {"bat": 2})
    changed = loop._opponent_unit_changes([
      {"name": "bat"}, {"name": "night-witch"},
    ])
    self.assertEqual(changed["added_unit_counts"], {"night-witch": 1})
    self.assertEqual(changed["removed_unit_counts"], {"bat": 1})
    self.assertTrue(changed["previous_frame_available"])


class TestTwoTapExecution(unittest.TestCase):
  def test_one_action_is_exactly_two_taps_then_actual_history_feedback(self):
    class Guard:
      def validate(self, captured, timer):
        return {"frame_id": captured.frame_id, "timer": timer, "ratio": "2.22"}
      def validate_evidence(self, captured, timer):
        return {"frame_id": captured.frame_id, "timer": timer, "ratio": "2.22",
                "freshness_required": False}

    class Source:
      def __init__(self): self.frame_id = 1
      def read_fresh(self):
        self.frame_id += 1
        return Captured(self.frame_id)

    class Runtime:
      def __init__(self): self.expected_hand = None
      def process(self, captured):
        return live.PerceptionTick(
          captured=captured,
          info={
            "time": 11,
            "cards": ["hog-rider", "fireball", "cannon", "the-log", "skeletons"],
            # A one-cost card can regenerate to the pre-play value before the
            # confirmation frame; exact hand rotation is still conclusive.
            "elixir": 10,
          },
          state={}, observed_action={}, reward=0.0, detection_count=1,
          perception_ms=1.0, sar_ms=1.0,
        )
      def set_expected_hand(self, cards): self.expected_hand = list(cards)

    class Feedback:
      def __init__(self): self.calls = []
      def record_executed_action(self, **values):
        self.calls.append(values)
        return 0

    client, feedback, runtime = FakeClient(), Feedback(), Runtime()
    with tempfile.TemporaryDirectory() as directory:
      loop = live.ResidentBattleLoop(
        client=client, source=Source(), runtime=runtime, feedback=feedback,
        guard=Guard(), modal_receipt_sha256="a" * 64,
        episode_receipt_sha256="b" * 64, output_dir=Path(directory),
        max_actions=1, max_seconds=5, decision_stride=1,
        allow_full_arena=False, minimum_action_interval=0,
      )
      tick = live.PerceptionTick(
        captured=Captured(1),
        info={
          "time": 10, "cards": ["fireball", "ice-spirit", "cannon", "the-log", "skeletons"],
          "elixir": 10,
        },
        state={}, observed_action={}, reward=0.0, detection_count=1,
        perception_ms=1.0, sar_ms=1.0,
      )
      pending = live.PendingAction(
        action={"slot": 1, "x": 3, "y": 28, "delay": 0},
        card="ice-spirit", cost=1, suggestion_id="c" * 64,
      )
      result = loop._execute(
        pending, tick, {"frame_id": 1, "timer": 10, "ratio": "2.22"}
      )
      self.assertEqual(result["taps_sent"], 2)
      self.assertTrue(result["placement_confirmed"])
      self.assertEqual(len(client.taps), 2)
      self.assertEqual(feedback.calls, [{"card_id": 1, "xy": [3, 28], "offset": 0}])
      self.assertEqual(runtime.expected_hand, ["fireball", "cannon", "the-log", "skeletons"])
      self.assertEqual(result["game_time"], 10)
      self.assertEqual(result["confirmed_game_time"], 11)
      self.assertEqual(result["model_source_frame"]["frame_id"], 1)
      self.assertEqual(result["model_source_frame"]["game_time"], 10)
      source_path = Path(directory) / "action_001" / result["model_source_frame"]["evidence_file"]
      source_image = cv2.imread(str(source_path))
      np.testing.assert_array_equal(source_image, tick.captured.image)
      self.assertEqual(
        result["model_source_frame"]["evidence_sha256"], live._sha256_file(source_path)
      )
      for metric in ("tap1_ms", "tap2_ms", "verification_ms", "source_frame_to_place_ms"):
        self.assertGreaterEqual(result[metric], 0.0)

  def test_two_strong_hand_only_frames_confirm_without_entering_policy(self):
    class Guard:
      def validate(self, captured, timer):
        return {"frame_id": captured.frame_id, "timer": timer, "ratio": "2.22"}
      def validate_evidence(self, captured, timer):
        return {"frame_id": captured.frame_id, "timer": timer, "ratio": "2.22",
                "freshness_required": False}

    class Source:
      def __init__(self): self.frame_id = 1
      def read_fresh(self):
        self.frame_id += 1
        return Captured(self.frame_id)

    class Runtime:
      def __init__(self):
        self.process_calls = 0
        self.last_perception_info = None
        self.last_perception_diagnostics = None
      def process(self, _captured):
        self.process_calls += 1
        correction = {
          "schema": live.shadow.CARD_CORRECTION_SCHEMA,
          "accepted": False,
          "reason": "assignment_margin_below_threshold",
          "cards": ["hog-rider", "fireball", "cannon", "the-log", "skeletons"],
          "hand_score_margin": 8.0,
          "min_margin": 2.0,
          "hand_cost_confidence": [.99, .99, .99, .99],
          "min_cost_confidence": .5,
        }
        self.last_perception_info = {"time": 11, "elixir": 10}
        self.last_perception_diagnostics = {
          "readiness_reason": "card_correction_rejected",
          "card_correction": correction,
        }
        return None
      def set_expected_hand(self, cards): self.expected_hand = list(cards)

    class Feedback:
      def __init__(self): self.calls = []
      def record_executed_action(self, **values):
        self.calls.append(values)
        return 0

    runtime, feedback, client = Runtime(), Feedback(), FakeClient()
    with tempfile.TemporaryDirectory() as directory:
      loop = live.ResidentBattleLoop(
        client=client, source=Source(), runtime=runtime, feedback=feedback,
        guard=Guard(), modal_receipt_sha256="a" * 64,
        episode_receipt_sha256="b" * 64, output_dir=Path(directory),
        max_actions=1, max_seconds=5, decision_stride=1,
        allow_full_arena=False, minimum_action_interval=0,
      )
      tick = live.PerceptionTick(
        captured=Captured(1),
        info={
          "time": 10,
          "cards": ["fireball", "ice-spirit", "cannon", "the-log", "skeletons"],
          "elixir": 10,
        },
        state={}, observed_action={}, reward=0.0, detection_count=1,
        perception_ms=1.0, sar_ms=1.0,
      )
      pending = live.PendingAction(
        action={"slot": 1, "x": 3, "y": 28, "delay": 0},
        card="ice-spirit", cost=1, suggestion_id="c" * 64,
      )
      result = loop._execute(
        pending, tick, {"frame_id": 1, "timer": 10, "ratio": "2.22"}
      )
      self.assertTrue(result["placement_confirmed"])
      self.assertEqual(runtime.process_calls, 2)
      self.assertEqual(runtime.expected_hand, ["fireball", "cannon", "the-log", "skeletons"])
      self.assertEqual(len(feedback.calls), 1)
      self.assertTrue(all(not row["ready"] for row in result["verification"]))
      self.assertTrue(all(row["verification_usable"] for row in result["verification"]))
      self.assertEqual(
        {row["verification_source"] for row in result["verification"]},
        {"hand_margin_only"},
      )

  def test_arena_tap_uses_the_policy_cell_center(self):
    action = live.one_action.SafeAction(slot=2, x=1, y=17, delay=0)
    _card, arena = live.ResidentBattleLoop._centered_action_points(action, "2.16")
    _legacy_card, legacy = live.one_action.action_relative_points(action, "2.16")
    self.assertGreater(arena[0], legacy[0])
    self.assertGreater(arena[1], legacy[1])
    # The offset is exactly half a policy cell in the source arena.
    expected_dx = .960 * ((570 / 18) / 2) / 576
    expected_dy = .700 * ((802 / 32) / 2) / 896
    self.assertAlmostEqual(arena[0] - legacy[0], expected_dx, places=6)
    self.assertAlmostEqual(arena[1] - legacy[1], expected_dy, places=6)

  def test_confirmation_signature_ignores_noisy_next_card(self):
    # The first element is the small Next thumbnail; the playable hand is 1:5.
    cards_a = ["musketeer", "cannon", "fireball", "the-log", "ice-spirit"]
    cards_b = ["skeletons-evolution", "cannon", "fireball", "the-log", "ice-spirit"]
    self.assertNotEqual(tuple(cards_a), tuple(cards_b))
    self.assertEqual(
      live.ResidentBattleLoop._confirmation_signature(cards_a, 6),
      live.ResidentBattleLoop._confirmation_signature(cards_b, 8),
    )

  def test_real_second_action_accepts_rotation_after_one_cost_regenerates(self):
    action_dir = ROOT / "ios/test_out/training_camp_live_continuous_v12/action_002"
    result = json.loads((action_dir / "result.json").read_text())
    usable = [
      row for row in result["verification"]
      if row.get("verification_source") == "visual_deck_rotation"
    ]
    self.assertGreaterEqual(len(usable), 2)
    self.assertTrue(all(row["checks"]["exact_hand_rotation"] for row in usable[-2:]))
    self.assertTrue(all(row["elixir"] > 7 for row in usable[-2:]))
    signatures = [
      live.ResidentBattleLoop._confirmation_signature(row["cards"], row["elixir"])
      for row in usable[-2:]
    ]
    self.assertEqual(signatures[0], signatures[1])

  def test_post_action_verifier_can_use_strong_hand_when_only_next_is_ambiguous(self):
    correction = {
      "schema": live.shadow.CARD_CORRECTION_SCHEMA,
      "accepted": False,
      "reason": "assignment_margin_below_threshold",
      "cards": ["skeletons", "the-log", "hog-rider", "fireball", "ice-golem"],
      "hand_score_margin": 4.2,
      "min_margin": 2.0,
      "hand_cost_confidence": [.99, .98, .97, .96],
      "min_cost_confidence": .5,
    }
    info, source = live.ResidentBattleLoop._post_action_verification_info(
      None,
      {"time": 11, "elixir": 8},
      {"readiness_reason": "card_correction_rejected", "card_correction": correction},
    )
    self.assertEqual(source, "hand_margin_only")
    self.assertEqual(info["cards"][1:], ["the-log", "hog-rider", "fireball", "ice-golem"])
    correction["hand_score_margin"] = 1.9
    self.assertEqual(
      live.ResidentBattleLoop._post_action_verification_info(
        None,
        {"time": 11, "elixir": 8},
        {"readiness_reason": "card_correction_rejected", "card_correction": correction},
      ),
      (None, None),
    )

  def test_real_hog_action_is_proved_by_visual_rotation_and_costs(self):
    action_dir = ROOT / "ios/test_out/training_camp_live_official_profile_v9/action_001"
    before = cv2.imread(str(action_dir / "before.png"), cv2.IMREAD_COLOR)
    after = cv2.imread(str(action_dir / "after.png"), cv2.IMREAD_COLOR)
    correction = {
      "schema": live.shadow.CARD_CORRECTION_SCHEMA,
      "reason": "assignment_margin_below_threshold",
      "cards": ["the-log", "musketeer", "skeletons", "cannon", "ice-golem"],
      "hand_costs": [4, 1, 3, 2],
      "hand_cost_confidence": [.99, .76, .94, .99],
      "min_cost_confidence": .5,
      "raw_empty_probability": [.001, .06, .001, .001, .003],
    }
    info, visual = live.ResidentBattleLoop._visual_deck_rotation_info(
      pre_cards=["ice-golem", "musketeer", "skeletons", "cannon", "hog-rider"],
      selected_slot=4,
      before=before,
      after=after,
      ratio="2.16",
      fallback_info={"time": 18, "elixir": 6},
      diagnostics={
        "readiness_reason": "card_correction_rejected",
        "card_correction": correction,
      },
    )
    self.assertEqual(
      info["cards"][1:], ["musketeer", "skeletons", "cannon", "ice-golem"]
    )
    self.assertTrue(visual["unchanged_slots_match"])
    self.assertTrue(visual["selected_slot_changed"])
    self.assertGreater(min(visual["hand_art_similarity"][:3]), .98)
    self.assertLess(visual["hand_art_similarity"][3], .10)
    correction["hand_costs"] = [4, 1, 3, 3]
    rejected, _visual = live.ResidentBattleLoop._visual_deck_rotation_info(
      pre_cards=["ice-golem", "musketeer", "skeletons", "cannon", "hog-rider"],
      selected_slot=4,
      before=before,
      after=after,
      ratio="2.16",
      fallback_info={"time": 18, "elixir": 6},
      diagnostics={
        "readiness_reason": "card_correction_rejected",
        "card_correction": correction,
      },
    )
    self.assertIsNone(rejected)

  def test_live_default_rejects_river_row_sixteen(self):
    action = live.one_action.SafeAction(slot=2, x=8, y=16, delay=0)
    with tempfile.TemporaryDirectory() as directory:
      loop = live.ResidentBattleLoop(
        client=FakeClient(), source=None, runtime=None, feedback=None, guard=None,
        modal_receipt_sha256="a" * 64, episode_receipt_sha256="b" * 64,
        output_dir=Path(directory), max_actions=1, max_seconds=5,
        decision_stride=1, allow_full_arena=False, minimum_action_interval=0,
      )
      pending = live.PendingAction(
        action={"slot": action.slot, "x": action.x, "y": action.y, "delay": 0},
        card="cannon", cost=3, suggestion_id="c" * 64,
      )
      tick = live.PerceptionTick(
        captured=Captured(1),
        info={"time": 10, "cards": ["next", "cannon", "a", "b", "d"], "elixir": 10},
        state={}, observed_action={}, reward=0.0, detection_count=1,
        perception_ms=1.0, sar_ms=1.0,
      )
      with self.assertRaisesRegex(live.LiveGateRejected, "clear the river"):
        loop._execute(pending, tick, {"ratio": "2.22"})
      self.assertEqual(loop.client.taps, [])


class TestArguments(unittest.TestCase):
  def test_defaults_are_bounded_and_input_requires_explicit_live(self):
    args = live.parse_args([])
    self.assertFalse(args.live)
    self.assertEqual(args.max_actions, 3)
    self.assertEqual(args.max_seconds, 45.0)
    self.assertFalse(args.allow_full_arena)
    parser = live.build_parser()
    destinations = {action.dest for action in parser._actions}
    self.assertFalse({"tap", "x", "y", "slot", "bundle_id"} & destinations)

  def test_remote_wda_or_mjpeg_urls_are_rejected(self):
    with self.assertRaises(ValueError):
      live.parse_args(["--mjpeg-url", "http://example.com:9100"])
    with self.assertRaises(ValueError):
      live.RestrictedWDAClient("http://example.com:8100")

  def test_wda_session_pins_low_latency_mjpeg_settings(self):
    client = live.RestrictedWDAClient()
    response = mock.Mock()
    response.json.return_value = {"sessionId": "safe-session"}
    client.http.post = mock.Mock(return_value=response)
    client._request = mock.Mock(return_value={})
    self.assertEqual(client.session(), "safe-session")
    settings_call = client._request.call_args
    self.assertEqual(settings_call.args[0:2], (
      "POST", "/session/safe-session/appium/settings"
    ))
    self.assertEqual(settings_call.args[2]["settings"], live.WDA_SETTINGS)
    self.assertEqual(live.WDA_SETTINGS["mjpegServerFramerate"], 30)
    self.assertEqual(live.WDA_SETTINGS["mjpegScalingFactor"], 50)
    self.assertEqual(live.WDA_SETTINGS["mjpegServerScreenshotQuality"], 60)


if __name__ == "__main__":
  unittest.main()
