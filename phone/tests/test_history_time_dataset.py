import copy
import math
import unittest

from ios.history_time_dataset import (
  bbd_action_successors, build_author_context_cohorts, build_encode_features,
  fill_encoded_tokens, load_author_context_cohorts, plan_bbd_context_cohorts, target_masks, timing_features,
)


def author_rows():
  rows, tokens = [], []
  for mode, indices in (("dense", [47, 48, 49, 50]),
                         ("phone_irregular", [0, 10, 20, 30, 40, 50]),
                         ("phone_irregular_10s", [10, 20, 30, 40, 50]),
                         ("phone_confirmation_gap", [0, 10, 20, 30, 40, 50]),
                         ("phone_confirmation_gap_10s", [10, 20, 30, 40, 50])):
    rows.append({"cohort": "author", "split": "train", "episode": "train_episode", "anchor": 50,
      "indices": indices, "actual_steps": len(indices), "mode": mode,
      "target": [1, 20, 5, 2], "position_ok": True, "target_verified": True,
      "hand_cards": [0, 1, 2, 3], "original_prediction": [0, 24, 4, 18] if not mode.endswith("10s") else [1, 20, 5, 2]})
    tokens.append(object())
  # A sealed row intentionally lacks every quality field: it must be ignored.
  rows.append({"split": "test"})
  tokens.append(object())
  return rows, tokens


def bbd_fixture(indices=None):
  states = [{"cards": [0, 1, 2, 3, 4], "unit_infos": [], "elixir": 5, "time": i // 2} for i in range(31)]
  rows = [{"valid": True, "source_pts": i * .5} for i in range(31)]
  action = {"video_t": 12.2, "slot": 2, "xy_cells": [4., 20.], "spatial_verified": True}
  data = {"rows": rows, "state": states, "verified_actions": [action]}
  indices = list(range(31)) if indices is None else indices
  record = {"cohort": "bbd", "split": "train", "episode": "battle", "anchor": indices[-1],
            "indices": indices, "actual_steps": len(indices), "mode": "chronological",
            "target": [1, 20, 4, 20], "target_verified": False, "position_ok": False,
            "event_time": 20., "original_prediction": [2, 21, 6, 18]}
  return data, record


class HistoryTimeDatasetTests(unittest.TestCase):
  def test_author_returns_exactly_three_canonical_views_per_anchor(self):
    rows, tokens = author_rows()
    original = copy.deepcopy(rows)
    result = build_author_context_cohorts(rows, tokens)
    for context in ("full50", "10s_preferred"):
      self.assertEqual([r["mode"] for r in result[context]["records"]],
                       ["dense", "phone_irregular", "phone_confirmation_gap"])
      self.assertEqual(len(result[context]["records"]), 3)
    self.assertEqual(rows, original)
    self.assertIs(result["full50"]["tokens"][0], tokens[0])
    self.assertIs(result["10s_preferred"]["tokens"][0], tokens[0])
    self.assertIs(result["10s_preferred"]["tokens"][1], tokens[2])
    self.assertEqual(result["summary"]["test_quality_read"], False)

  def test_both_author_contexts_keep_same_full_baseline_and_unchanged_target(self):
    rows, tokens = author_rows()
    result = build_author_context_cohorts(rows, tokens)
    for old, short in zip(result["full50"]["records"], result["10s_preferred"]["records"]):
      self.assertEqual(old["baseline_prediction"], short["baseline_prediction"])
      self.assertEqual(short["target"], [1, 20, 5, 2])
      self.assertEqual(old["paired_key"], short["paired_key"])
      self.assertTrue(short["slot_target_mask"])
      self.assertTrue(short["position_target_mask"])

  def test_author_uses_index_div5_not_rounded_state_time_and_padding_not_valid(self):
    rows, tokens = author_rows()
    result = build_author_context_cohorts(rows, tokens)["full50"]["records"][0]
    self.assertEqual(result["source_times_seconds"], [9.4, 9.6, 9.8, 10.])
    self.assertAlmostEqual(result["span_seconds"], .6)
    self.assertEqual(result["time_features"][3][2], 1)
    self.assertEqual(result["time_features"][4], [0., 0., 0.])

  def test_author_fallback_is_explicit_original_not_false_ten_seconds(self):
    rows, tokens = author_rows()
    rows[1]["indices"] = [0, 10, 20, 30, 40, 60]
    rows[1].update(anchor=60)
    rows[2].update(anchor=60, indices=[0, 10, 20, 30, 40, 60], actual_steps=6,
                   trim_rejected=True, fallback_to_original_full_history=True)
    # Other modes are separate anchors and remain paired.
    result = build_author_context_cohorts(rows, tokens)
    fallback = next(r for r in result["10s_preferred"]["records"] if r["mode"] == "phone_irregular")
    self.assertFalse(fallback["window_limit_met"])
    self.assertFalse(fallback["non_native"])

  def test_author_missing_pair_changed_label_duplicate_and_test_role_fail(self):
    rows, tokens = author_rows()
    with self.assertRaises(ValueError):
      build_author_context_cohorts(rows[:2], tokens[:2])
    rows[2]["target"] = [2, 20, 5, 2]
    with self.assertRaises(ValueError):
      build_author_context_cohorts(rows, tokens)
    rows, tokens = author_rows()
    with self.assertRaises(ValueError):
      build_author_context_cohorts(rows + [rows[0]], tokens + [tokens[0]])
    with self.assertRaises(ValueError):
      build_author_context_cohorts(rows, tokens, allowed_splits=("test",))

  def test_bbd_changed_history_has_none_tokens_until_true_reencoding(self):
    data, record = bbd_fixture()
    token = object()
    result = plan_bbd_context_cohorts([record], [token], {"battle": data})
    self.assertIs(result["full50"]["tokens"][0], token)
    self.assertIsNone(result["10s_preferred"]["tokens"][0])
    plan = result["encode_plans"][0]
    self.assertEqual(plan["indices"], list(range(10, 31)))
    self.assertEqual(plan["record"]["span_seconds"], 10.)
    self.assertEqual(plan["record"]["target"], record["target"])
    self.assertEqual(plan["cohort_row"], 0)
    self.assertEqual(plan["record"]["clock"], "actual_video_source_pts")

  def test_bbd_action_goes_to_first_real_valid_successor_not_future_event(self):
    data, record = bbd_fixture()
    data["rows"][25]["valid"] = False
    data["state"][25] = None
    record["indices"].remove(25)
    record["actual_steps"] -= 1
    data["verified_actions"].append({"video_t": 17., "slot": 4, "xy_cells": [9, 20], "spatial_verified": False})
    result = plan_bbd_context_cohorts([record], [object()], {"battle": data})
    plan = result["encode_plans"][0]
    i = plan["indices"].index(26)
    self.assertEqual(plan["previous_actions"][i], {"card_id": 2, "xy": [4., 20.]})
    self.assertEqual(sum(a["card_id"] != 0 for a in plan["previous_actions"]), 1)
    self.assertTrue(all(i <= record["anchor"] for i in plan["indices"]))

  def test_bbd_unchanged_context_reuses_tokens_and_unknown_masks_not_labels(self):
    data, record = bbd_fixture(list(range(15, 31)))
    token = object()
    result = plan_bbd_context_cohorts([record, {"split": "test"}], [token, object()], {"battle": data})
    self.assertEqual(result["encode_plans"], [])
    row = result["10s_preferred"]["records"][0]
    self.assertIs(result["10s_preferred"]["tokens"][0], token)
    self.assertEqual(row["target"], [1, 20, 4, 20])
    self.assertTrue(row["timing_target_mask"])
    self.assertFalse(row["slot_target_mask"])
    self.assertFalse(row["position_target_mask"])
    self.assertTrue(row["delay_censored"])

  def test_bbd_insufficient_window_retains_full_as_explicit_fallback(self):
    data, _ = bbd_fixture()
    data["verified_actions"] = []
    ids = [0, 1, 2, 28, 29, 30]
    _, record = bbd_fixture(ids)
    result = plan_bbd_context_cohorts([record], [object()], {"battle": data})
    short = result["10s_preferred"]["records"][0]
    self.assertTrue(short["trim_rejected"])
    self.assertFalse(short["window_limit_met"])
    self.assertFalse(short["non_native"])
    self.assertEqual(result["encode_plans"], [])
    self.assertEqual(short["indices"], ids)

  def test_bbd_omitted_action_and_collisions_fail_not_as_noops(self):
    data, record = bbd_fixture()
    record["indices"].remove(25)
    record["actual_steps"] -= 1
    with self.assertRaisesRegex(ValueError, "omitted"):
      plan_bbd_context_cohorts([record], [object()], {"battle": data})
    data, record = bbd_fixture()
    data["verified_actions"].append({"video_t": 12.3, "slot": 3, "xy_cells": [5, 20], "spatial_verified": False})
    aligned = bbd_action_successors(data)
    self.assertNotIn(25, aligned["actions"])
    self.assertIn(25, aligned["collision_times"])
    with self.assertRaisesRegex(ValueError, "collision"):
      plan_bbd_context_cohorts([record], [object()], {"battle": data})

  def test_reliable_spatial_target_needs_source_proof(self):
    data, record = bbd_fixture()
    record.update(target_verified=True, position_ok=True, target=[1, 20, 4, 2])
    with self.assertRaisesRegex(ValueError, "independent"):
      plan_bbd_context_cohorts([record], [object()], {"battle": data})
    record["event_time"] = 12.2
    result = plan_bbd_context_cohorts([record], [object()], {"battle": data})
    self.assertTrue(result["full50"]["records"][0]["position_target_mask"])

  def test_encode_features_only_calls_injected_pure_builder_with_past_actions(self):
    data, record = bbd_fixture()
    plan = plan_bbd_context_cohorts([record], [object()], {"battle": data})["encode_plans"][0]
    features = build_encode_features(plan, lambda state, action: (state["elixir"], action["card_id"]),
                                     state_filter=lambda state: (state, {"audit": True}))
    self.assertEqual(len(features), len(plan["indices"]))
    self.assertEqual(features[15], (5, 2))

  def test_materialization_requires_all_and_only_true_new_encodings(self):
    data, record = bbd_fixture()
    cohort = plan_bbd_context_cohorts([record], [object()], {"battle": data})["10s_preferred"]
    for fill in ({}, {0: None}, {0: object(), 1: object()}):
      with self.assertRaises(ValueError):
        fill_encoded_tokens(cohort, fill)
    new = object()
    result = fill_encoded_tokens(cohort, {0: new})
    self.assertIs(result["tokens"][0], new)
    self.assertFalse(result["records"][0]["requires_encode"])
    self.assertIsNone(cohort["tokens"][0])

  def test_timing_and_target_validation(self):
    for times in ([1, 1, 2, 3], [1, 2, 3, math.nan], [1, 2, 3]):
      with self.assertRaises(ValueError):
        timing_features(times)
    masks = target_masks({"cohort": "bbd", "target": [-1, -1, -1, 2], "position_ok": False})
    self.assertFalse(masks["slot_target_mask"])
    self.assertTrue(masks["timing_target_mask"])
    with self.assertRaises(ValueError):
      target_masks({"cohort": "author", "target": [1, 40, 4, 2], "position_ok": True})

  def test_sealed_author_test_requires_explicit_switch_and_no_mixed_splits(self):
    # No real sealed data is opened for these guards.  Invalid selections fail
    # before even accessing this deliberately nonexistent source directory.
    missing = "/private/tmp/katacr-history-time-no-test-file-is-opened"
    for kwargs in ({"allowed_splits": ("test",)},
                   {"allowed_splits": ("train", "test"), "allow_sealed_test": True},
                   {"allowed_splits": ("validation", "test"), "allow_sealed_test": True},
                   {"allowed_splits": ("test", "test"), "allow_sealed_test": True}):
      with self.assertRaises(ValueError):
        load_author_context_cohorts(missing, **kwargs)
    # The explicit test-only switch is recognized, then source access begins.
    # Reaching this missing file is intentional; no real test row is read.
    with self.assertRaises(FileNotFoundError):
      load_author_context_cohorts(missing, allowed_splits=("test",), allow_sealed_test=True)


if __name__ == "__main__":
  unittest.main()
