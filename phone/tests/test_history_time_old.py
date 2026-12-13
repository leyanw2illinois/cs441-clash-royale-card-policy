import copy
import tempfile
import unittest

from ios.check_history_time_old import choose_candidate, plan_author_history, score_old_groups


def fixture():
  states = [{"cards": [0, 1, 2, 3, 4], "time": i // 5, "elixir": 5, "unit_infos": []} for i in range(155)]
  actions = [{"card_id": 0, "xy": None} for _ in states]
  actions[119] = {"card_id": 2, "xy": [4., 20.]}
  actions[152] = {"card_id": 1, "xy": [5., 21.]}
  indices = sorted(set(range(3, 151, 3)) | {120})[-50:]
  row = {"cohort": "author", "split": "validation", "episode": "old_20240512_000112_episode1",
         "anchor": 150, "indices": indices, "actual_steps": 50, "mode": "8",
         "target": [0, 21, 5, 2], "position_ok": True}
  return row, {"state": states, "action": actions}


class HistoryTimeOldTests(unittest.TestCase):
  def test_absent_selection_skips_without_reading_protocol_or_any_test(self):
    with tempfile.TemporaryDirectory() as directory:
      self.assertIsNone(choose_candidate(directory))

  def test_full_policy_reuses_exact_real_indices_and_past_action_alignment(self):
    row, replay = fixture()
    snapshot = copy.deepcopy(row)
    plan = plan_author_history(row, replay, "full50")
    self.assertFalse(plan["requires_encode"])
    self.assertEqual(plan["indices"], row["indices"])
    position = plan["indices"].index(120)
    self.assertEqual(plan["previous_actions"][position], replay["action"][119])
    self.assertTrue(all(i <= row["anchor"] for i in plan["indices"]))
    self.assertEqual(row, snapshot)

  def test_ten_second_policy_requires_true_full_model_reencoding_not_token_slice(self):
    row, replay = fixture()
    plan = plan_author_history(row, replay, "10s_preferred")
    self.assertTrue(plan["requires_encode"])
    self.assertTrue(all(i >= 100 for i in plan["indices"]))
    self.assertIn(120, plan["indices"])
    self.assertEqual(plan["record"]["target"], row["target"])
    self.assertEqual(len(plan["states"]), len(plan["previous_actions"]))
    self.assertEqual(plan["game_timesteps"], [replay["state"][i]["time"] for i in plan["indices"]])
    self.assertLessEqual(plan["record"]["span_seconds"], 10)

  def test_short_window_falls_back_without_invented_states_or_enabled_residual(self):
    row, replay = fixture()
    row.update(indices=[3, 6, 9, 120, 147, 150], actual_steps=6)
    plan = plan_author_history(row, replay, "10s_preferred")
    self.assertFalse(plan["requires_encode"])
    self.assertTrue(plan["record"]["fallback_to_original_full_history"])
    self.assertFalse(plan["record"]["non_native"])
    self.assertEqual(plan["indices"], row["indices"])

  def test_missing_past_action_wrong_target_and_nonold_author_are_rejected(self):
    row, replay = fixture()
    row["indices"].remove(120)
    row["actual_steps"] -= 1
    with self.assertRaisesRegex(ValueError, "omitted"):
      plan_author_history(row, replay, "full50")
    row, replay = fixture()
    row["target"][0] = 3
    with self.assertRaisesRegex(ValueError, "target"):
      plan_author_history(row, replay, "full50")
    row, replay = fixture()
    row["episode"] = "forbidden_recording"
    with self.assertRaisesRegex(ValueError, "only the old"):
      plan_author_history(row, replay, "full50")

  def test_old_nonregression_does_not_require_another_wait_improvement(self):
    row, replay = fixture()
    record = plan_author_history(row, replay, "full50")["record"]
    pred = [[0, 21, 5, 2]]
    report = score_old_groups([record], pred, pred)
    self.assertTrue(report["passed"])
    self.assertFalse(report["improvement_required"])

  def test_native_or_fallback_predictions_must_be_identical(self):
    row, replay = fixture()
    record = plan_author_history(row, replay, "full50")["record"]
    record["non_native"] = False
    report = score_old_groups([record], [[1, 20, 4, 2]], [[0, 21, 5, 2]])
    self.assertIn("author:8:native_or_fallback_not_identical", report["failures"])

  def test_unknown_bbd_slot_and_spatial_labels_are_not_scored_as_truth(self):
    record = {"cohort": "bbd", "episode": "Badr", "anchor": 1, "mode": "chronological",
              "target": [1, 20, 4, 2], "slot_target_mask": False, "position_target_mask": False,
              "position_ok": False, "non_native": True}
    report = score_old_groups([record], [[0, 1, 2, 2]], [[3, 30, 17, 2]])
    score = report["groups"]["bbd:chronological"]["candidate"]
    self.assertEqual(score["slot_n"], 0)
    self.assertEqual(score["position_n"], 0)
    self.assertTrue(report["passed"])


if __name__ == "__main__":
  unittest.main()
