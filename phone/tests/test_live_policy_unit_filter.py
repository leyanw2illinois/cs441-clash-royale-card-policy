"""Mocked-SAR integration tests; no models, WDA, or phone operations."""

import copy
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tests.test_training_camp_live import Captured, live


LABELS = {0: "king-tower", 1: "queen-tower", 2: "cannoneer-tower",
          3: "dagger-duchess-tower", 4: "dagger-duchess-tower-bar",
          5: "tower-bar", 6: "king-tower-bar", 24: "bat", 83: "zappy"}


class MockArena:
  def __init__(self):
    # Raw false Zappy remains a raw detection after policy-state filtering.
    self.data = np.array([
      [298, 48, 345, 100, 95, .67, 83, 1],
      [80, 520, 100, 540, 96, .90, 24, 1],
      [270, 700, 320, 770, 97, .95, 0, 0],
    ], dtype=np.float32)

  def get_data(self):
    return self.data


class LivePolicyUnitFilterTests(unittest.TestCase):
  def setUp(self):
    labels = types.ModuleType("katacr.constants.label_list")
    labels.idx2unit = LABELS
    self.labels_patch = mock.patch.dict(sys.modules, {
      "katacr.constants": types.ModuleType("katacr.constants"),
      "katacr.constants.label_list": labels,
    })
    self.labels_patch.start()
    self.addCleanup(self.labels_patch.stop)
    self.readiness_patch = mock.patch.object(
      live.shadow, "_frame_readiness", return_value=(True, "ready"))
    self.readiness = self.readiness_patch.start()
    self.addCleanup(self.readiness_patch.stop)

  def make_runtime(self, units):
    state = {
      "time": 30, "cards": [0, 1, 2, 3, 4], "elixir": 10,
      "unit_infos": units,
    }
    observed = {"xy": None, "card_id": 0}
    arena = MockArena()
    info = {
      "time": 30, "arena": arena, "cards": ["next", "one", "two", "three", "four"],
      "elixir": 10, "card_correction": {"accepted": True},
    }
    runtime = live.LiveModelRuntime(
      source_root=Path("/tmp/not-used"), checkpoint_root=Path("/tmp/not-used"),
      paddleocr_root=Path("/tmp/not-used"), policy_dir=Path("/tmp/not-used"),
      policy_epoch=3, rtg=3, torch_device="cpu", decision_stride=1,
    )
    runtime.cycle_episode_id = "mock-filter-episode"
    runtime.sar = types.SimpleNamespace(
      update=mock.Mock(return_value=(info, {})),
      state_builder=types.SimpleNamespace(get_state=mock.Mock(return_value=state)),
      action_builder=types.SimpleNamespace(get_action=mock.Mock(return_value=observed)),
      known_deck_card_corrector=types.SimpleNamespace(set_cycle_frame_context=mock.Mock()),
    )
    runtime.policy = types.SimpleNamespace(add_observation=mock.Mock(), replace_action=mock.Mock())
    runtime.aligner = types.SimpleNamespace(observe=mock.Mock(return_value=types.SimpleNamespace(
      previous_action=observed, patches=[])))
    return runtime, state, info, arena

  def normal_units(self):
    return [
      {"cls": 0, "bel": 0, "xy": np.array([8.9, 28.3]),
       "bar1": None, "bar2": None},
      {"cls": 24, "bel": 1, "xy": np.array([.01, 31.999]),
       "bar1": np.arange(24).reshape(2, 4, 3), "bar2": None,
       "body": np.arange(12).reshape(2, 2, 3), "custom": {"track": [96]}},
      {"cls": 83, "bel": 1, "xy": np.array([10.019989, -.314372]),
       "bar1": None, "bar2": None},
    ]

  def test_process_uses_filtered_state_and_preserves_raw_detector_evidence(self):
    runtime, raw_state, info, arena = self.make_runtime(self.normal_units())
    before_boxes = arena.data.copy()
    raw_coordinates = [unit["xy"].copy() for unit in raw_state["unit_infos"]]
    tick = runtime.process(Captured(583))

    self.assertIsNotNone(tick)
    self.assertEqual([unit["cls"] for unit in tick.state["unit_infos"]], [0, 24])
    self.assertEqual([unit["name"] for unit in tick.policy_units], ["king-tower", "bat"])
    self.assertIn("zappy", [box["name"] for box in tick.raw_detections])
    self.assertEqual(tick.detection_count, 3)
    self.assertIs(tick.info, info)
    self.assertIs(runtime.last_perception_info, info)
    np.testing.assert_array_equal(arena.data, before_boxes)
    self.assertEqual(len(raw_state["unit_infos"]), 3)
    for unit, xy in zip(raw_state["unit_infos"], raw_coordinates):
      np.testing.assert_array_equal(unit["xy"], xy)
    diagnostic = tick.policy_unit_filter
    self.assertIs(diagnostic, runtime.last_perception_diagnostics["policy_unit_filter"])
    self.assertEqual(diagnostic["excluded_unit_count"], 1)
    self.assertEqual(diagnostic["excluded"][0]["name"], "zappy")
    self.assertEqual(diagnostic["excluded"][0]["reason"], "center_outside_arena")
    self.assertLess(diagnostic["excluded"][0]["xy"][1], 0)
    json.dumps(diagnostic, allow_nan=False)
    runtime.sar.known_deck_card_corrector.set_cycle_frame_context.assert_called_once_with(
      "mock-filter-episode", 583)

  def test_append_observation_sends_filtered_not_raw_state_into_policy(self):
    runtime, raw_state, _, _ = self.make_runtime(self.normal_units())
    tick = runtime.process(Captured(583))
    alignment = runtime.append_observation(tick)
    runtime.policy.add_observation.assert_called_once_with(
      tick.state, alignment.previous_action, 0.0)
    policy_state = runtime.policy.add_observation.call_args.args[0]
    self.assertIs(policy_state, tick.state)
    self.assertIsNot(policy_state, raw_state)
    self.assertNotIn(83, [unit["cls"] for unit in policy_state["unit_infos"]])
    self.assertEqual(policy_state["cards"], raw_state["cards"])
    self.assertEqual(policy_state["time"], raw_state["time"])
    self.assertEqual(policy_state["elixir"], raw_state["elixir"])
    self.assertIn(83, [unit["cls"] for unit in raw_state["unit_infos"]])

  def test_retained_unit_arrays_and_metadata_do_not_alias_sar_state(self):
    runtime, raw_state, _, _ = self.make_runtime(self.normal_units())
    raw_unit = raw_state["unit_infos"][1]
    snapshot = copy.deepcopy(raw_unit)
    tick = runtime.process(Captured(583))
    kept = tick.state["unit_infos"][1]
    np.testing.assert_array_equal(kept["bar1"], snapshot["bar1"])
    np.testing.assert_array_equal(kept["body"], snapshot["body"])
    kept["xy"][0] = 17
    kept["bar1"][0, 0, 0] = 99
    kept["body"][0, 0, 0] = 88
    kept["custom"]["track"].append(123)
    tick.state["cards"][0] = 999
    np.testing.assert_array_equal(raw_unit["xy"], snapshot["xy"])
    np.testing.assert_array_equal(raw_unit["bar1"], snapshot["bar1"])
    np.testing.assert_array_equal(raw_unit["body"], snapshot["body"])
    self.assertEqual(raw_unit["custom"], snapshot["custom"])
    self.assertEqual(raw_state["cards"], [0, 1, 2, 3, 4])

  def test_nan_tower_rejects_frame_instead_of_encoding_or_dropping_tower(self):
    units = self.normal_units()
    units[0]["xy"] = np.array([np.nan, 28.3])
    runtime, raw_state, info, arena = self.make_runtime(units)
    boxes = arena.data.copy()
    tick = runtime.process(Captured(583))
    self.assertIsNone(tick)
    self.assertEqual(runtime.last_perception_diagnostics["readiness_reason"], "invalid_tower_center")
    diagnostic = runtime.last_perception_diagnostics["policy_unit_filter"]
    self.assertEqual(diagnostic["preserved_towers_with_invalid_center"][0]["name"], "king-tower")
    self.assertEqual(diagnostic["preserved_towers_with_invalid_center"][0]["reason"], "non_finite_xy")
    self.assertTrue(np.isnan(raw_state["unit_infos"][0]["xy"][0]))
    self.assertEqual(len(raw_state["unit_infos"]), 3)
    self.assertIs(runtime.last_perception_info, info)
    np.testing.assert_array_equal(arena.data, boxes)
    runtime.policy.add_observation.assert_not_called()
    runtime.aligner.observe.assert_not_called()
    json.dumps(diagnostic, allow_nan=False)

  def test_each_tower_body_with_missing_or_malformed_center_rejects_frame(self):
    for cls, xy in ((0, None), (1, [3]), (2, [8, np.inf]), (3, ["8", 4])):
      with self.subTest(cls=cls, xy=xy):
        runtime, _, _, _ = self.make_runtime([{"cls": cls, "bel": 1, "xy": xy}])
        self.assertIsNone(runtime.process(Captured(583)))
        self.assertEqual(runtime.last_perception_diagnostics["readiness_reason"], "invalid_tower_center")
        runtime.policy.add_observation.assert_not_called()

  def test_finite_edge_tower_body_is_retained_without_clamping(self):
    runtime, _, _, _ = self.make_runtime([
      {"cls": 3, "bel": 1, "xy": np.array([18.1, -.1])},
      {"cls": 83, "bel": 1, "xy": np.array([10, -.1])},
    ])
    tick = runtime.process(Captured(583))
    self.assertIsNotNone(tick)
    self.assertEqual(len(tick.state["unit_infos"]), 1)
    np.testing.assert_array_equal(tick.state["unit_infos"][0]["xy"], [18.1, -.1])
    self.assertTrue(tick.policy_units[0]["is_tower"])
    self.assertEqual(tick.policy_unit_filter["preserved_towers_with_invalid_center"][0]["reason"],
                     "center_outside_arena")

  def test_nonfinite_non_tower_is_filtered_without_rejecting_valid_towers(self):
    runtime, _, _, _ = self.make_runtime([
      {"cls": 1, "bel": 1, "xy": [3, 5]},
      {"cls": 83, "bel": 1, "xy": [10, np.nan]},
      {"cls": 5, "bel": 1, "xy": [4, -2]},
    ])
    tick = runtime.process(Captured(583))
    self.assertIsNotNone(tick)
    self.assertEqual([unit["cls"] for unit in tick.state["unit_infos"]], [1])
    self.assertEqual(tick.policy_unit_filter["excluded_by_reason"],
                     {"non_finite_xy": 1, "center_outside_arena": 1})

  def test_not_ready_sar_frame_never_encodes_units_or_adds_policy_history(self):
    runtime, _, _, _ = self.make_runtime(self.normal_units())
    self.readiness.return_value = (False, "hand_not_ready")
    self.assertIsNone(runtime.process(Captured(583)))
    runtime.sar.state_builder.get_state.assert_not_called()
    runtime.policy.add_observation.assert_not_called()
    self.assertEqual(runtime.last_perception_diagnostics["readiness_reason"], "hand_not_ready")

  def test_decision_event_logs_exclusion_diagnostic_and_raw_false_detection(self):
    runtime, _, _, _ = self.make_runtime(self.normal_units())
    runtime.policy.history_steps = 1  # No candidate and therefore no taps.
    tick = runtime.process(Captured(583))
    client = types.SimpleNamespace(active_app=lambda: {"bundleId": live.CLASH_ROYALE})
    source = types.SimpleNamespace(read_fresh=mock.Mock(return_value=Captured(584)))
    guard = types.SimpleNamespace(
      validate=lambda captured, timer: {"frame_id": captured.frame_id, "timer": timer},
      result_overlay_score=lambda image: 1.0,  # Exit after exactly one decision.
    )
    with tempfile.TemporaryDirectory() as directory:
      loop = live.ResidentBattleLoop(
        client=client, source=source, runtime=runtime, feedback=None, guard=guard,
        modal_receipt_sha256="a" * 64, episode_receipt_sha256="b" * 64,
        output_dir=Path(directory), max_actions=1, max_seconds=5,
        decision_stride=1, allow_full_arena=False,
      )
      result = loop.run(tick)
      rows = [json.loads(line) for line in loop.events_path.read_text().splitlines()]
    self.assertEqual(result["actions"], 0)
    self.assertEqual(result["decisions"], 1)
    self.assertEqual(result["stop_reason"], "result_overlay")
    decision = rows[0]
    self.assertEqual(decision["policy_unit_filter"]["excluded_unit_count"], 1)
    self.assertEqual(decision["policy_unit_filter"]["excluded"][0]["name"], "zappy")
    self.assertIn("zappy", [box["name"] for box in decision["opponent_perception"]["raw_detections"]])
    self.assertEqual([unit["name"] for unit in decision["opponent_perception"]["policy_units"]], ["bat"])


if __name__ == "__main__":
  unittest.main()
