import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "ios/analyze_training_camp_run.py"
SPEC = importlib.util.spec_from_file_location("analyze_training_camp_run", SCRIPT)
analyzer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analyzer)


class TestTrainingCampRunAnalysis(unittest.TestCase):
  @staticmethod
  def write_json(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")

  @staticmethod
  def write_events(root, rows):
    (root / "events.jsonl").write_text(
      "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

  def test_suggestions_and_rejections_do_not_count_as_placements(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      self.write_events(root, [{
        "event": "decision_tick", "frame_id": 1, "game_time": 10,
        "raw_candidate": {"slot": 4, "x": 1, "y": 17, "delay": 0},
        "candidate_rejected": "decision_frame_stale_after_policy",
        "perception_ms": 800, "policy_ms": 400,
        "decision_age_after_policy_ms": 1250, "gate": {"frame_age_ms": 850},
      }])
      result = analyzer.analyze_run(root)
      self.assertEqual(result["counts"]["candidate_count"], 1)
      self.assertEqual(result["counts"]["confirmed_placements"], 0)
      self.assertEqual(result["counts"]["attempted_actions"], 0)
      self.assertEqual(result["candidate_rejections"], {"decision_frame_stale_after_policy": 1})
      self.assertIsNone(result["metrics_ms"]["source_frame_to_place_ms"]["p50"])

  def test_deduplicates_confirmed_result_and_recovers_unlogged_failed_attempt(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      confirmed = {
        "event": "action_executed", "suggestion_id": "success", "taps_sent": 2,
        "placement_confirmed": True, "card_consumed_confirmed": True,
        "recognized_card": "hog-rider", "game_time": 10, "confirmed_game_time": 12,
        "tap1_ms": 200, "tap2_ms": 400, "verification_ms": 1600,
        "source_frame_to_place_ms": 1800, "evidence_dir": str(root / "action_001"),
      }
      self.write_events(root, [{
        "event": "decision_tick", "frame_id": 1, "game_time": 10,
        "policy_ms": 300, "raw_candidate": {"slot": 4},
        "suggestion": {"suggestion_id": "success"}, "execution": confirmed,
      }])
      self.write_json(root, "action_001/result.json", confirmed)
      self.write_json(root, "action_002/result.json", {
        "event": "action_rejected_by_game", "suggestion_id": "failed", "taps_sent": 2,
        "placement_confirmed": False, "game_time": 15,
        "model_source_frame": {"frame_id": 2, "captured_at": "2026-10-11T06:00:00+00:00"},
        "tap1_ms": 300, "tap2_ms": 500, "verification_ms": 4000,
        "source_frame_to_place_ms": 2200,
      })
      result = analyzer.analyze_run(root)
      counts = result["counts"]
      self.assertEqual(counts["decision_count"], 2)
      self.assertEqual(counts["candidate_count"], 2)
      self.assertEqual(counts["decisions_recovered_from_action_results"], 1)
      self.assertEqual(counts["action_records"], 2)
      self.assertEqual(counts["attempted_actions"], 2)
      self.assertEqual(counts["confirmed_placements"], 1)
      self.assertEqual(counts["taps_sent"], 4)
      self.assertEqual(result["metrics_ms"]["tap_ms"], {"count": 4, "p50": 350.0, "max": 500.0})
      self.assertEqual(result["metrics_ms"]["verification_ms"]["p50"], 2800.0)
      self.assertEqual(result["metrics_ms"]["source_frame_to_place_ms"]["max"], 2200.0)
      self.assertTrue(result["action_timeline"][1]["recovered_unlogged_decision"])

  def test_opponent_changes_use_policy_units_and_tolerate_partial_last_line(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      rows = []
      for frame, names in enumerate(([], ["giant"], ["giant", "balloon"], ["balloon"]), 1):
        rows.append({
          "event": "decision_tick", "frame_id": frame, "game_time": frame,
          "opponent_perception": {
            "policy_units": [{"name": name, "bel": 1} for name in names],
            "raw_detections": [{"name": "unfused-unit", "bel": 1}],
          },
        })
      self.write_events(root, rows)
      with (root / "events.jsonl").open("a") as log:
        log.write('{"event":')
      result = analyzer.analyze_run(root)
      self.assertEqual(result["opponent_policy_classes"], ["balloon", "giant"])
      self.assertEqual(result["opponent_class_changes"][2]["added_unit_counts"], {"balloon": 1})
      self.assertEqual(result["opponent_class_changes"][3]["removed_unit_counts"], {"giant": 1})
      self.assertEqual(len(result["input_warnings"]), 1)

  def test_legacy_deferred_execution_does_not_duplicate_the_prior_candidate(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      execution = {
        "event": "action_executed", "suggestion_id": "deferred", "taps_sent": 2,
        "placement_confirmed": True,
      }
      self.write_events(root, [
        {"event": "decision_tick", "frame_id": 1,
         "suggestion": {"suggestion_id": "deferred", "suggestion": {"slot": 4}}},
        {"event": "decision_tick", "frame_id": 2, "execution": execution},
      ])
      result = analyzer.analyze_run(root)
      self.assertEqual(result["counts"]["candidate_count"], 1)
      self.assertEqual(result["counts"]["candidates_recovered_from_action_results"], 0)
      self.assertEqual(result["counts"]["confirmed_placements"], 1)

  def test_cli_writes_only_analysis_and_leaves_inputs_untouched(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      self.write_json(root, "summary.json", {"status": "incomplete"})
      before = (root / "summary.json").read_bytes()
      self.assertEqual(analyzer.main([str(root)]), 0)
      self.assertEqual((root / "summary.json").read_bytes(), before)
      self.assertEqual({path.name for path in root.iterdir()}, {"summary.json", "analysis.json"})
      self.assertEqual(json.loads((root / "analysis.json").read_text())["counts"]["confirmed_placements"], 0)


if __name__ == "__main__":
  unittest.main()
