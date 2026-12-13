import ast
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ios/training_camp_shadow.py"
SPEC = importlib.util.spec_from_file_location("training_camp_shadow", SCRIPT)
shadow = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = shadow
SPEC.loader.exec_module(shadow)


class TestShadowSafety(unittest.TestCase):
  def test_environment_is_forced_closed(self):
    env = {
      "KATACR_CONTROL": "wda",
      "KATACR_TAP_MODE": "shell",
      "KATACR_ENABLE_LIVE_TAPS": "YES",
      "KATACR_ALLOW_FILE_LIVE_CONTROL": "YES",
    }
    removed = shadow.enforce_shadow_environment(env)
    self.assertEqual(env["KATACR_CONTROL"], "none")
    self.assertEqual(env["KATACR_TAP_MODE"], "dry")
    self.assertNotIn("KATACR_ENABLE_LIVE_TAPS", env)
    self.assertNotIn("KATACR_ALLOW_FILE_LIVE_CONTROL", env)
    self.assertEqual(set(removed), {
      "KATACR_ENABLE_LIVE_TAPS", "KATACR_ALLOW_FILE_LIVE_CONTROL"
    })
    shadow.assert_shadow_environment(env)

  def test_environment_tampering_fails_closed(self):
    env = {"KATACR_CONTROL": "wda", "KATACR_TAP_MODE": "dry"}
    with self.assertRaisesRegex(RuntimeError, "KATACR_CONTROL"):
      shadow.assert_shadow_environment(env)
    env = {
      "KATACR_CONTROL": "none", "KATACR_TAP_MODE": "dry",
      "KATACR_ENABLE_LIVE_TAPS": "YES",
    }
    with self.assertRaisesRegex(RuntimeError, "live-control"):
      shadow.assert_shadow_environment(env)

  def test_source_contains_no_device_control_call_path(self):
    tree = ast.parse(SCRIPT.read_text())
    forbidden_calls = {
      "tap", "tap_rel", "tap_px", "drag", "launch", "activate", "home", "session", "_req"
    }
    found = {
      node.func.attr
      for node in ast.walk(tree)
      if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
      and node.func.attr in forbidden_calls
    }
    self.assertEqual(found, set())
    imports = {
      alias.name
      for node in ast.walk(tree)
      if isinstance(node, (ast.Import, ast.ImportFrom))
      for alias in node.names
    }
    self.assertFalse({"WDAClient", "WDAController", "InteractEnv", "SARDaemon"} & imports)


class TestShadowArguments(unittest.TestCase):
  def test_exactly_one_frame_source_is_required(self):
    with self.assertRaises(SystemExit):
      shadow.parse_args([])
    with self.assertRaises(SystemExit):
      shadow.parse_args(["--image", "/tmp/frame.png", "--wda"])

  def test_defaults_select_shadow_resources(self):
    args = shadow.parse_args(["--image", "/tmp/frame.png"])
    self.assertEqual(args.repeat, 1)
    self.assertEqual(args.warmup_frames, 4)
    self.assertEqual(args.source_root, Path("/Users/leyanwang/tools/KataCR"))
    self.assertTrue(str(args.policy_dir).endswith("/ckpt"))
    self.assertEqual(args.paddleocr_root, Path("/Users/leyanwang/tools/KataCR-paddleocr/paddleocr"))
    self.assertIsNone(args.training_receipt)
    self.assertEqual(args.torch_device, "auto")

  def test_finite_bounds_are_enforced(self):
    for argv in (
      ["--image", "/tmp/frame.png", "--repeat", "0"],
      ["--wda", "--max-frames", "601"],
      ["--wda", "--warmup-frames", "1"],
    ):
      with self.subTest(argv=argv), self.assertRaises(SystemExit):
        shadow.parse_args(argv)
    with self.assertRaises(ValueError):
      shadow.parse_args(["--wda", "--read-timeout", "60"])

  def test_live_source_requires_receipt(self):
    with self.assertRaisesRegex(ValueError, "training-receipt"):
      shadow.parse_args(["--wda"])

  def test_mjpeg_url_is_strictly_local_port_9100(self):
    receipt = "/tmp/receipt.json"
    for url in (
      "https://127.0.0.1:9100", "http://127.0.0.1:8100",
      "http://example.com:9100", "http://127.0.0.1:9100/redirect",
      "http://user:pass@127.0.0.1:9100",
    ):
      with self.subTest(url=url), self.assertRaises(SystemExit):
        shadow.parse_args([
          "--wda", "--training-receipt", receipt, "--wda-mjpeg", url,
        ])
    args = shadow.parse_args([
      "--wda", "--training-receipt", receipt,
      "--wda-mjpeg", "http://localhost:9100",
    ])
    self.assertEqual(args.wda_mjpeg, "http://localhost:9100")


class TestShadowCoordinates(unittest.TestCase):
  def test_action_boundaries_and_own_half_marker(self):
    low = shadow.validate_model_action([1, 0, 0, 0])
    high = shadow.validate_model_action([4, 17, 31, 20])
    self.assertFalse(low["safe_own_half"])
    self.assertTrue(high["safe_own_half"])
    self.assertEqual((high["slot"], high["x"], high["y"], high["delay"]), (4, 17, 31, 20))

  def test_out_of_range_action_is_rejected_not_clamped(self):
    for action in ([0, 0, 16, 0], [5, 0, 16, 0], [1, -1, 16, 0],
                   [1, 18, 16, 0], [1, 0, 32, 0], [1, 0, 16, 21]):
      with self.subTest(action=action), self.assertRaises(ValueError):
        shadow.validate_model_action(action)

  def test_supported_screen_ratios(self):
    class Frame:
      def __init__(self, shape): self.shape = shape
    self.assertEqual(shadow.supported_ratio(Frame((2796, 1290, 3))), "2.16")
    self.assertEqual(shadow.supported_ratio(Frame((1280, 576, 3))), "2.22")
    self.assertIsNone(shadow.supported_ratio(Frame((1000, 1000, 3))))


class TestTrainingReceipt(unittest.TestCase):
  def make_receipt(self, directory: Path, created_at=None):
    created_at = created_at or datetime.now(timezone.utc)
    hashes = {}
    for name in ("before", "after", "proof"):
      path = directory / f"{name}.png"
      path.write_bytes((name + "-image").encode())
      hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = {
      "schema": shadow.TRAINING_RECEIPT_SCHEMA,
      "operation": shadow.TRAINING_RECEIPT_OPERATION,
      "created_at": created_at.isoformat(),
      "ok": True,
      "tapped": True,
      "active_before": {"bundleId": shadow.CLASH_ROYALE_BUNDLE},
      "active_after": {"bundleId": shadow.CLASH_ROYALE_BUNDLE},
      "match_scores": {
        "training_text": 0.999, "ok_button": 0.998, "modal": 0.997,
      },
      "tap_relative": [0.68, 0.58],
    }
    for name in ("before", "after", "proof"):
      receipt[f"{name}_file"] = f"{name}.png"
      receipt[f"{name}_sha256"] = hashes[name]
    path = directory / "receipt.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")
    return path, receipt

  def test_receipt_binds_fresh_local_evidence_hashes(self):
    with tempfile.TemporaryDirectory() as tmp:
      path, _ = self.make_receipt(Path(tmp))
      result = shadow.validate_training_receipt(path)
      self.assertEqual(result["schema"], shadow.TRAINING_RECEIPT_SCHEMA)
      self.assertRegex(result["sha256"], r"^[0-9a-f]{64}$")
      self.assertEqual(result["evidence"]["after"]["path"].name, "after.png")

  def test_receipt_rejects_stale_or_tampered_evidence(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      now = datetime.now(timezone.utc)
      path, _ = self.make_receipt(root, now - timedelta(seconds=61))
      with self.assertRaisesRegex(ValueError, "not current"):
        shadow.validate_training_receipt(path, now=now)

      path, _ = self.make_receipt(root, now)
      (root / "after.png").write_bytes(b"tampered")
      with self.assertRaisesRegex(ValueError, "hash mismatch"):
        shadow.validate_training_receipt(path, now=now)

  def test_receipt_rejects_weak_score_and_path_escape(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      path, receipt = self.make_receipt(root)
      receipt["match_scores"]["modal"] = 0.5
      path.write_text(json.dumps(receipt), encoding="utf-8")
      with self.assertRaisesRegex(ValueError, "accepted range"):
        shadow.validate_training_receipt(path)
      receipt["match_scores"]["modal"] = 0.999
      receipt["proof_file"] = "../proof.png"
      path.write_text(json.dumps(receipt), encoding="utf-8")
      with self.assertRaisesRegex(ValueError, "basename"):
        shadow.validate_training_receipt(path)


class TestBattleReadiness(unittest.TestCase):
  def valid_info(self):
    cards = ["a", "b", "c", "d", "e"]
    return {
      "time": 10,
      "cards": cards,
      "card2idx": {name: index for index, name in enumerate(cards)},
      "elixir": 5,
    }

  def test_cards_must_be_complete_unique_and_known(self):
    info = self.valid_info()
    self.assertEqual(shadow._frame_readiness(info, 1), (True, "ready"))
    cases = (
      (["empty", "b", "c", "d", "e"], "empty_cards"),
      (["a", "b", "c", "d", "d"], "duplicate_cards"),
      (["a", "b", "c", "d", "mystery"], "unknown_cards"),
    )
    for cards, reason in cases:
      broken = self.valid_info()
      broken["cards"] = cards
      with self.subTest(reason=reason):
        self.assertEqual(shadow._frame_readiness(broken, 1), (False, reason))

  def test_nonfinite_timer_and_elixir_fail_closed(self):
    info = self.valid_info()
    info["time"] = float("nan")
    self.assertEqual(shadow._frame_readiness(info, 1)[1], "timer_not_recognized")
    info = self.valid_info()
    info["elixir"] = float("nan")
    self.assertEqual(shadow._frame_readiness(info, 1)[1], "elixir_not_recognized")

  def test_rejected_card_correction_fails_closed(self):
    info = self.valid_info()
    info["card_correction"] = {
      "schema": shadow.CARD_CORRECTION_SCHEMA,
      "accepted": False,
      "reason": "assignment_margin_below_threshold",
    }
    self.assertEqual(
      shadow._frame_readiness(info, 1),
      (False, "card_correction_rejected"),
    )

  def test_trainer_requires_literal_high_confidence_ocr(self):
    class Frame:
      shape = (100, 50, 3)
      def __getitem__(self, _key): return self

    class OCR:
      def __init__(self, result): self.result = result
      def __call__(self, _frame, pil=False): return self.result

    good = [[[[0, 0]], ("Trainer Cheddar II", 0.99)]]
    weak = [[[[0, 0]], ("Trainer Cheddar II", 0.20)]]
    other = [[[[0, 0]], ("BBD", 0.99)]]
    self.assertTrue(shadow.recognize_trainer(Frame(), OCR(good))["matched"])
    self.assertFalse(shadow.recognize_trainer(Frame(), OCR(weak))["matched"])
    self.assertFalse(shadow.recognize_trainer(Frame(), OCR(other))["matched"])


class TestKnownDeckCardCorrection(unittest.TestCase):
  def card_scores(self, expected):
    import numpy as np

    scores = np.full((5, len(shadow.HOG_26_DECK)), 1e-6, np.float64)
    for row, card in enumerate(expected):
      scores[row, shadow.HOG_26_DECK.index(card)] = .99
    return scores

  @staticmethod
  def cost_scores(costs, confidence=.99):
    import numpy as np

    scores = np.full((len(costs), 5), 1e-6, np.float64)
    for row, cost in enumerate(costs):
      scores[row, cost] = confidence
    return scores

  def test_hero_and_evolution_names_collapse_to_policy_base(self):
    self.assertEqual(shadow.normalize_policy_card_name("musketeer-hero"), "musketeer")
    self.assertEqual(shadow.normalize_policy_card_name("cannon-ev1"), "cannon")
    self.assertEqual(
      shadow.normalize_policy_card_name("ice-spirit-evolution"), "ice-spirit"
    )

  def test_audited_phone_deck_manifest_matches_runtime_profile(self):
    path = ROOT / "ios/card_db/hog_26_current.json"
    profile = json.loads(path.read_text(encoding="utf-8"))
    self.assertEqual(shadow.CARD_PROFILE_PATH, path)
    self.assertEqual(shadow.CARD_PROFILE["schema"], "katacr.card_profile/v1")
    self.assertEqual(
      shadow.CARD_PROFILE["sha256"], hashlib.sha256(path.read_bytes()).hexdigest()
    )
    self.assertEqual(tuple(profile["policy_labels"]), shadow.HOG_26_DECK)
    self.assertEqual(
      {card["policy_label"]: card["elixir"] for card in profile["cards"]},
      shadow.HOG_26_COSTS,
    )
    for evidence in profile["local_phone_evidence"]:
      evidence_path = (path.parent / evidence["file"]).resolve()
      self.assertTrue(evidence_path.is_file())
      self.assertEqual(
        hashlib.sha256(evidence_path.read_bytes()).hexdigest(), evidence["sha256"]
      )
    variants = [card["live_variant"] for card in profile["cards"]]
    self.assertEqual(len(variants), len(set(variants)))
    self.assertEqual(
      sum(isinstance(card.get("official_asset"), dict) for card in profile["cards"]),
      3,
    )

  def test_cost_constrained_unique_assignment_repairs_new_art(self):
    import numpy as np

    expected = ["skeletons", "ice-spirit", "musketeer", "cannon", "the-log"]
    scores = self.card_scores(expected)
    # Simulate the stale checkpoint strongly mistaking Hero Musketeer for Log.
    scores[2, :] = 1e-6
    scores[2, shadow.HOG_26_DECK.index("the-log")] = .95
    scores[2, shadow.HOG_26_DECK.index("musketeer")] = .03
    # The final Log is also visually confused with a cost-4 card.  Its visible
    # 2-cost badge and the all-different constraint must still recover it.
    scores[4, :] = 1e-6
    scores[4, shadow.HOG_26_DECK.index("hog-rider")] = .90
    scores[4, shadow.HOG_26_DECK.index("the-log")] = .02
    result = shadow.solve_known_deck_assignment(
      scores,
      self.cost_scores([1, 4, 3, 2]),
    )
    self.assertTrue(result["accepted"])
    self.assertEqual(result["cards"], expected)
    self.assertEqual(result["hand_costs"], [1, 4, 3, 2])
    self.assertGreaterEqual(result["score_margin"], shadow.CARD_CORRECTION_MIN_MARGIN)
    self.assertTrue(np.isfinite(result["score"]))

  def test_ambiguous_assignment_is_rejected(self):
    import numpy as np

    scores = np.ones((5, len(shadow.HOG_26_DECK)), np.float64)
    result = shadow.solve_known_deck_assignment(
      scores,
      self.cost_scores([1, 4, 3, 2]),
    )
    self.assertFalse(result["accepted"])
    self.assertEqual(result["reason"], "assignment_margin_below_threshold")
    self.assertEqual(result["score_margin"], 0.0)

  def test_next_only_ambiguity_preserves_a_strong_hand_margin(self):
    import numpy as np

    expected = ["cannon", "skeletons", "musketeer", "the-log", "hog-rider"]
    scores = self.card_scores(expected)
    # The animated Next thumbnail is equally compatible with two unused cards,
    # while every playable slot remains visually and cost-wise unambiguous.
    scores[0, :] = 1e-6
    scores[0, shadow.HOG_26_DECK.index("cannon")] = .5
    scores[0, shadow.HOG_26_DECK.index("ice-golem")] = .5
    result = shadow.solve_known_deck_assignment(
      scores,
      self.cost_scores([1, 4, 2, 4]),
    )
    self.assertFalse(result["accepted"])
    self.assertEqual(result["reason"], "assignment_margin_below_threshold")
    self.assertEqual(result["score_margin"], 0.0)
    self.assertGreaterEqual(
      result["hand_score_margin"], shadow.CARD_CORRECTION_MIN_MARGIN
    )

  def test_visible_next_cost_resolves_new_art_thumbnail(self):
    expected = ["ice-golem", "fireball", "the-log", "ice-spirit", "cannon"]
    scores = self.card_scores(expected)
    # Simulate a Hero thumbnail that the stale artwork model calls Musketeer.
    scores[0, :] = 1e-6
    scores[0, shadow.HOG_26_DECK.index("musketeer")] = .90
    scores[0, shadow.HOG_26_DECK.index("ice-golem")] = .05
    result = shadow.solve_known_deck_assignment(
      scores,
      self.cost_scores([2, 4, 2, 1, 3]),
    )
    self.assertTrue(result["accepted"])
    self.assertEqual(result["cards"], expected)
    self.assertEqual(result["next_cost"], 2)
    self.assertEqual(result["visible_costs"], [2, 4, 2, 1, 3])

  def test_verified_cycle_hand_recovers_only_a_unique_cost_next(self):
    result = {
      "reason": "assignment_margin_below_threshold",
      "cards": ["the-log", "musketeer", "skeletons", "cannon", "ice-golem"],
      "next_cost": 2,
    }
    expected = ["musketeer", "skeletons", "cannon", "ice-golem"]
    self.assertTrue(shadow.expected_hand_assignment_is_unique(result, expected))
    # Three different four-cost cards remain possible for this synthetic hand;
    # the temporal prior must not turn that thumbnail into a guess.
    result["cards"] = ["fireball", *expected]
    result["next_cost"] = 4
    self.assertFalse(shadow.expected_hand_assignment_is_unique(result, expected))
    result["cards"] = ["the-log", "fireball", "skeletons", "cannon", "ice-golem"]
    result["next_cost"] = 2
    self.assertFalse(shadow.expected_hand_assignment_is_unique(result, expected))

  def test_uncertain_cost_is_rejected_before_assignment(self):
    costs = self.cost_scores([1, 4, 3, 2])
    costs[0, 1] = .49
    result = shadow.solve_known_deck_assignment(
      self.card_scores(["cannon", "skeletons", "fireball", "the-log", "hog-rider"]),
      costs,
    )
    self.assertFalse(result["accepted"])
    self.assertEqual(result["reason"], "cost_confidence_below_threshold")

  def test_invalid_probability_shapes_do_not_fall_back(self):
    import numpy as np

    with self.assertRaisesRegex(ValueError, "shape"):
      shadow.solve_known_deck_assignment(
        np.ones((4, len(shadow.HOG_26_DECK))),
        self.cost_scores([1, 4, 3, 2]),
      )

class TestActionAlignment(unittest.TestCase):
  NOOP = {"card_id": 0, "xy": None, "offset": 0}

  def test_offset_repair_then_previous_action_shift(self):
    aligner = shadow.ObservedActionAligner(decision_stride=2, max_offset_frames=20)
    first = aligner.observe(self.NOOP)
    self.assertEqual(first.previous_action["card_id"], 0)
    second = aligner.observe({"card_id": 2, "xy": [4.5, 20.5], "offset": 2})
    self.assertEqual(second.offset_steps, 1)
    self.assertEqual(second.raw_index, 0)
    self.assertEqual(second.previous_action["card_id"], 2)
    self.assertEqual(second.patches, ())

  def test_late_offset_returns_historical_feature_patch(self):
    aligner = shadow.ObservedActionAligner(decision_stride=2, max_offset_frames=20)
    aligner.observe(self.NOOP)
    aligner.observe(self.NOOP)
    result = aligner.observe({"card_id": 3, "xy": [7, 18], "offset": 4})
    self.assertEqual(result.raw_index, 0)
    self.assertEqual(result.previous_action["card_id"], 0)
    self.assertEqual(result.patches[0][0], 1)
    self.assertEqual(result.patches[0][1]["card_id"], 3)

  def test_offset_before_history_and_invalid_action_fail_closed(self):
    aligner = shadow.ObservedActionAligner(decision_stride=2, max_offset_frames=4)
    with self.assertRaisesRegex(ValueError, "before the audited"):
      aligner.observe({"card_id": 1, "xy": [1, 20], "offset": 4})
    with self.assertRaisesRegex(ValueError, "offset out of range"):
      aligner.observe({"card_id": 1, "xy": [1, 20], "offset": 5})
    with self.assertRaisesRegex(ValueError, "no-op"):
      aligner.observe({"card_id": 0, "xy": [1, 20], "offset": 0})

  def test_verified_execution_becomes_next_previous_action(self):
    aligner = shadow.ObservedActionAligner(decision_stride=2, max_offset_frames=20)
    aligner.observe(self.NOOP)
    index = aligner.record_executed_action({"card_id": 4, "xy": [8, 24]})
    self.assertEqual(index, 0)
    next_tick = aligner.observe(self.NOOP)
    self.assertEqual(next_tick.previous_action["card_id"], 4)


class TestPolicyGuards(unittest.TestCase):
  def test_nonfinite_logits_are_rejected(self):
    for logits in ([0.0, float("nan")], [0.0, float("inf")], []):
      with self.subTest(logits=logits), self.assertRaises(ValueError):
        shadow._softmax(logits)

  def test_rtg_updates_before_next_state_and_action_can_be_patched(self):
    import numpy as np

    dataset = types.ModuleType("katacr.policy.offline.dataset")
    def build_feature(state, action):
      state_feature = {
        "arena": np.array([state["time"]]),
        "arena_mask": np.array([True]),
        "cards": np.array(state["cards"], np.int32),
        "elixir": np.array(state["elixir"], np.int32),
      }
      return state_feature, shadow.PolicyRuntime._action_feature(action)
    dataset.build_feature = build_feature
    modules = {
      "katacr": types.ModuleType("katacr"),
      "katacr.policy": types.ModuleType("katacr.policy"),
      "katacr.policy.offline": types.ModuleType("katacr.policy.offline"),
      "katacr.policy.offline.dataset": dataset,
    }
    runtime = shadow.PolicyRuntime.__new__(shadow.PolicyRuntime)
    runtime.initial_rtg = runtime.rtg = 3.0
    runtime.state_keys = shadow.PolicyRuntime.state_keys
    runtime.action_keys = shadow.PolicyRuntime.action_keys
    runtime.states = {key: [] for key in runtime.state_keys}
    runtime.actions = {key: [] for key in runtime.action_keys}
    runtime.rtgs, runtime.timesteps = [], []
    runtime.config = types.SimpleNamespace(max_timestep=100)
    state0 = {"time": 1, "cards": [0, 1, 2, 3, 4], "elixir": 5}
    state1 = {"time": 2, "cards": [0, 1, 2, 3, 4], "elixir": 6}
    with mock.patch.dict(sys.modules, modules):
      runtime.add_observation(state0, {"card_id": 0, "xy": None}, 0.75)
      runtime.add_observation(state1, {"card_id": 2, "xy": [4, 20]}, 0.5)
    self.assertEqual([float(value) for value in runtime.rtgs], [3.0, 2.5])
    self.assertEqual(int(runtime.actions["select"][1]), 2)
    runtime.replace_action(0, {"card_id": 3, "xy": [5, 21]})
    self.assertEqual(int(runtime.actions["select"][0]), 3)


class TestMjpegTransport(unittest.TestCase):
  def test_content_type_requires_multipart_boundary(self):
    self.assertEqual(
      shadow._validate_mjpeg_content_type(
        "multipart/x-mixed-replace; boundary=BoundaryString"
      ),
      "BoundaryString",
    )
    for value in (None, "image/jpeg", "multipart/x-mixed-replace"):
      with self.subTest(value=value), self.assertRaises(ValueError):
        shadow._validate_mjpeg_content_type(value)

  def test_get_disables_redirects_and_environment_proxies(self):
    calls = []
    sessions = []

    class Response:
      status_code = 200
      headers = {"Content-Type": "multipart/x-mixed-replace; boundary=x"}
      def close(self): pass

    class Session:
      def __init__(self):
        self.trust_env = True
        sessions.append(self)
      def get(self, *args, **kwargs):
        calls.append((args, kwargs))
        return Response()
      def close(self): pass

    requests = types.ModuleType("requests")
    requests.Session = Session
    with mock.patch.dict(sys.modules, {"requests": requests}), mock.patch.object(
      shadow.ReadOnlyMjpegSource, "_decode", lambda self: None
    ):
      source = shadow.ReadOnlyMjpegSource("http://127.0.0.1:9100", 1.0)
      source.thread.join(timeout=1)
      source.close()
    self.assertFalse(sessions[0].trust_env)
    self.assertFalse(calls[0][1]["allow_redirects"])
    self.assertEqual(calls[0][0], ("http://127.0.0.1:9100",))


if __name__ == "__main__":
  unittest.main(verbosity=2)
