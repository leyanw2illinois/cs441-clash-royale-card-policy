import ast
import importlib.util
import json
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ios/policy_unit_filter.py"
SPEC = importlib.util.spec_from_file_location("policy_unit_filter", SCRIPT)
unit_filter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(unit_filter)
LABELS = {0: "king-tower", 1: "queen-tower", 2: "cannoneer-tower",
          3: "dagger-duchess-tower", 4: "dagger-duchess-tower-bar",
          5: "tower-bar", 6: "king-tower-bar", 24: "bat", 83: "zappy",
          97: "night-witch", 103: "rascal-boy"}


class PolicyUnitFilterTests(unittest.TestCase):
  def apply(self, units, **fields):
    state = {"unit_infos": units, "time": 30, "cards": [1, 2, 3, 4, 5],
             "elixir": 10, **fields}
    result, diagnostics = unit_filter.filter_policy_units(state, idx2unit=LABELS)
    # Every diagnostics branch must be legal strict JSON, including NaN inputs.
    json.dumps(diagnostics, allow_nan=False)
    return state, result, diagnostics

  def test_saved_negative_y_zappy_is_rejected_before_quantization(self):
    raw = {"cls": np.int64(83), "xy": np.array([10.019989, -.314372]), "bel": 1}
    state, result, diagnostics = self.apply([raw])
    self.assertEqual(result["unit_infos"], [])
    self.assertEqual(diagnostics["excluded_unit_count"], 1)
    self.assertEqual(diagnostics["excluded"][0]["cls"], 83)
    self.assertEqual(diagnostics["excluded"][0]["name"], "zappy")
    self.assertEqual(diagnostics["excluded"][0]["reason"], "center_outside_arena")
    self.assertAlmostEqual(diagnostics["excluded"][0]["xy"][1], -.314372)
    self.assertLess(state["unit_infos"][0]["xy"][1], 0)
    self.assertFalse(diagnostics["coordinates_clamped"])

  def test_lower_edges_inside_centers_and_just_inside_upper_edges_are_kept(self):
    centers = ([0, 0], [17.999999, 31.999999], [0, 31.9], [17.9, 0],
               [np.float32(.01), np.float32(.02)])
    _, result, diagnostics = self.apply([{"cls": 24, "xy": xy} for xy in centers])
    self.assertEqual(len(result["unit_infos"]), len(centers))
    self.assertEqual(diagnostics["excluded_unit_count"], 0)
    self.assertEqual(result["unit_infos"][1]["xy"], centers[1])

  def test_upper_edges_and_negative_epsilon_centers_are_not_clamped(self):
    centers = ([18, 10], [2, 32], [-1e-12, 1], [1, -1e-12], [19, 40])
    _, result, diagnostics = self.apply([{"cls": 24, "xy": xy} for xy in centers])
    self.assertEqual(result["unit_infos"], [])
    self.assertEqual(diagnostics["excluded_by_reason"], {"center_outside_arena": 5})
    self.assertEqual([row["xy"] for row in diagnostics["excluded"]], list(centers))

  def test_real_tower_bodies_are_preserved_even_outside_or_missing_center(self):
    units = [{"cls": 0, "xy": [-2, -2]}, {"cls": 1, "xy": [19, 33]},
             {"cls": 2, "xy": None}, {"cls": 3, "xy": [np.nan, np.inf]}]
    _, result, diagnostics = self.apply(units)
    self.assertEqual([unit["cls"] for unit in result["unit_infos"]], [0, 1, 2, 3])
    self.assertEqual(diagnostics["excluded_unit_count"], 0)
    self.assertEqual(len(diagnostics["preserved_towers_with_invalid_center"]), 4)

  def test_bars_and_lookalike_names_are_not_tower_body_exceptions(self):
    units = [{"cls": cls, "xy": [5, -1]} for cls in (4, 5, 6)]
    units.append({"cls": 83, "name": "king-tower", "xy": [5, -1]})
    _, result, diagnostics = self.apply(units)
    self.assertEqual(result["unit_infos"], [])
    self.assertEqual(diagnostics["excluded_unit_count"], 4)
    self.assertEqual(diagnostics["preserved_towers_with_invalid_center"], [])

  def test_missing_malformed_and_nonfinite_non_tower_coordinates(self):
    invalid = (None, [], [1], [1, 2, 3], "1,2", ["1", 2],
               [np.nan, 2], [1, np.inf], [False, 2], np.array([[1], [2]]))
    units = [{"cls": 83, "xy": xy} for xy in invalid] + [{"cls": 24}]
    _, result, diagnostics = self.apply(units)
    self.assertEqual(result["unit_infos"], [])
    self.assertEqual(diagnostics["excluded_by_reason"], {
      "missing_xy": 2, "invalid_xy": 7, "non_finite_xy": 2})

  def test_class_id_is_not_truncated_or_boolean_tower_number(self):
    units = [{"cls": cls, "xy": [3, -1]} for cls in (True, False, np.bool_(True), 0.1, "0")]
    _, result, diagnostics = self.apply(units)
    self.assertEqual(result["unit_infos"], [])
    self.assertEqual(diagnostics["excluded_unit_count"], 5)

  def test_all_retained_features_and_raw_evidence_are_independent_copies(self):
    bar = np.arange(24).reshape(2, 4, 3)
    body = np.arange(12).reshape(2, 2, 3)
    unit = {"cls": 97, "bel": 1, "xy": np.array([3.3, 18.3]),
            "bar1": bar, "bar2": None, "body": body, "custom": {"ids": [12, 13]}}
    raw = {"bbox": np.array([20, 30, 40, 50]), "confidence": .7}
    state, result, _ = self.apply([unit], raw_detector_evidence=[raw])
    kept = result["unit_infos"][0]
    np.testing.assert_array_equal(kept["xy"], unit["xy"])
    np.testing.assert_array_equal(kept["bar1"], bar)
    np.testing.assert_array_equal(kept["body"], body)
    self.assertEqual(kept["custom"], unit["custom"])
    self.assertEqual(result["cards"], state["cards"])
    self.assertEqual(result["time"], 30)
    kept["bar1"][0, 0, 0] = 99
    kept["body"][0, 0, 0] = 88
    kept["xy"][0] = 17
    kept["custom"]["ids"].append(99)
    result["cards"][0] = 999
    result["raw_detector_evidence"][0]["bbox"][0] = 100
    self.assertEqual(bar[0, 0, 0], 0)
    self.assertEqual(body[0, 0, 0], 0)
    self.assertEqual(unit["xy"][0], 3.3)
    self.assertEqual(unit["custom"]["ids"], [12, 13])
    self.assertEqual(state["cards"][0], 1)
    self.assertEqual(raw["bbox"][0], 20)

  def test_unknown_legal_classes_are_not_whitelisted_away(self):
    _, result, diagnostics = self.apply([{"cls": 999, "xy": [8, 17]},
                                        {"cls": None, "xy": [9, 18]}])
    self.assertEqual(len(result["unit_infos"]), 2)
    self.assertEqual(diagnostics["excluded_unit_count"], 0)

  def test_empty_missing_and_bad_unit_records_are_auditable(self):
    _, result, diagnostics = self.apply([])
    self.assertEqual(result["unit_infos"], [])
    self.assertEqual(diagnostics["raw_unit_count"], 0)
    result, _ = unit_filter.filter_policy_units({"time": 3}, idx2unit=LABELS)
    self.assertEqual(result, {"time": 3})
    _, result, diagnostics = self.apply([None, "not-a-unit"])
    self.assertEqual(result["unit_infos"], [])
    self.assertEqual(diagnostics["excluded_by_reason"], {"invalid_unit_record": 2})
    for bad in (None, 4, "not-units", {}):
      with self.subTest(bad=bad), self.assertRaises(ValueError):
        unit_filter.filter_policy_units({"unit_infos": bad}, idx2unit=LABELS)

  def test_saved_ablation_fixture_only_removes_outside_non_tower_centers(self):
    evidence_path = ROOT / "ios/test_out/out_of_arena_ablation_20261011.json"
    evidence = json.loads(evidence_path.read_text())
    frame = evidence["records"][0]["frames"][0]
    units = [{"cls": item["class_id"], "xy": item["xy_cell"], "bel": item["bel"],
              "bar1_present": item["bar1_present"], "bar2_present": item["bar2_present"]}
             for item in frame["units"]]
    _, result, diagnostics = self.apply(units)
    self.assertEqual(diagnostics["excluded_unit_count"], 1)
    self.assertEqual(diagnostics["excluded"][0]["name"], "zappy")
    self.assertEqual(len(result["unit_infos"]), len(units) - 1)
    self.assertTrue(any(item["cls"] == 0 for item in result["unit_infos"]))

  def test_tower_body_names_match_installed_author_source_without_model_import(self):
    labels_path = Path("/Users/leyanwang/tools/KataCR/katacr/constants/label_list.py")
    if not labels_path.exists():
      self.skipTest("author checkout is not installed")
    tree = ast.parse(labels_path.read_text())
    names = next(ast.literal_eval(node.value) for node in tree.body
                 if isinstance(node, ast.Assign) and any(
                   isinstance(target, ast.Name) and target.id == "tower_unit_list"
                   for target in node.targets))
    self.assertEqual(set(names), unit_filter.TOWER_BODY_NAMES)
    self.assertTrue(all("bar" not in name for name in names))


if __name__ == "__main__":
  unittest.main()
