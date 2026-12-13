import unittest
import numpy as np

from ios.early_time_cache_data import (
  assemble_window, author_source_plan, bbd_source_plan, event_window, position_embedding_key,
  recent_indices,
)


class EarlyTimeCacheDataTests(unittest.TestCase):
  vocabulary = {"cannon": 0, "empty": 1, "hog-rider": 3, "musketeer": 7}

  def test_author_identity_is_pre_action_not_rotated_successor(self):
    replay = {"state": [{"cards": [3, 0, 7, 3, 0]}, {"cards": [0, 3, 7, 3, 0]}],
              "action": [{"card_id": 1, "xy": [4, 20]}, {"card_id": 0, "xy": None}]}
    plan = author_source_plan(replay, self.vocabulary)
    event = plan["events"][1]
    self.assertEqual(event["card_policy_id"], 0)
    self.assertNotEqual(event["card_policy_id"], replay["state"][1]["cards"][1])
    self.assertEqual(event["event_time"], 0)
    self.assertEqual(event["confirmation_time"], .2)
    self.assertEqual(plan["previous_actions"][1], replay["action"][0])

  def test_empty_or_unknown_identity_is_not_fabricated(self):
    replay = {"state": [{"cards": [3, 1, 7, 3, 0]}, {"cards": [0, 3, 7, 3, 0]}],
              "action": [{"card_id": 1, "xy": [4, 20]}, {"card_id": 0, "xy": None}]}
    plan = author_source_plan(replay, self.vocabulary)
    self.assertFalse(plan["events"][1]["card_identity_known"])
    self.assertEqual(plan["events"][1]["card_policy_id"], -1)

  def bbd(self):
    return {"rows": [{"valid": True, "source_pts": float(i)} for i in range(8)],
      "state": [{"cards": [3, 7, 0, 3, 0]} for _ in range(8)],
      "verified_actions": [{"video_t": 1.5, "slot": 1, "card": "cannon", "xy_cells": [4, 20],
                            "spatial_verified": True, "corroborating_index": 5,
                            "spatial_evidence": [{"source_pts": 6.}]}]}

  def test_bbd_identity_from_verified_label_not_successor_hand_slot(self):
    data = self.bbd()
    plan = bbd_source_plan(data, self.vocabulary)
    self.assertEqual(plan["events"][2]["card_policy_id"], 0)
    self.assertEqual(data["state"][2]["cards"][1], 7)
    self.assertEqual(plan["events"][2]["confirmation_time"], 5.)

  def test_future_confirmation_and_future_xy_proof_cannot_enable_memory(self):
    plan = bbd_source_plan(self.bbd(), self.vocabulary)
    early = event_window([0, 1, 2, 3], plan["source_times"], plan["events"])
    self.assertTrue(early["action_event_mask"][2])
    self.assertFalse(early["verified"][2])
    middle = event_window([1, 2, 3, 5], plan["source_times"], plan["events"])
    self.assertTrue(middle["verified"][1])
    self.assertFalse(middle["xy_verified"][1])
    self.assertEqual(list(middle["xy"][1]), [0, 0])
    late = event_window([1, 2, 5, 6], plan["source_times"], plan["events"])
    self.assertTrue(late["xy_verified"][1])

  def test_missing_corroboration_and_unknown_label_stay_masked(self):
    data = self.bbd()
    data["verified_actions"][0].pop("corroborating_index")
    data["verified_actions"][0]["card"] = "unknown-modern"
    plan = bbd_source_plan(data, self.vocabulary)
    events = event_window([1, 2, 6, 7], plan["source_times"], plan["events"])
    self.assertFalse(events["verified"].any())
    self.assertEqual(events["card_ids"][1], -1)

  def test_recent_is_real_suffix_reranked_or_explicit_fallback(self):
    times = [i * .5 for i in range(51)]
    result = recent_indices(list(range(51)), times)
    self.assertEqual(result["indices"], list(range(30, 51)))
    self.assertFalse(result["fallback"])
    short = recent_indices([0, 1, 2, 49, 50], times, min_steps=4)
    self.assertTrue(short["fallback"])
    self.assertEqual(short["indices"], [0, 1, 2, 49, 50])

  def test_assembly_uses_special_padding_and_true_local_axes(self):
    bank = {"frame_indices": np.array([20, 30, 40]),
      "initial_global_posfree": np.arange(3 * 2 * 192).reshape(3, 2, 192),
      "local_projections": np.arange(3 * 6 * 192).reshape(3, 6, 192)}
    pad = {"initial_global_posfree": np.full((2, 192), -7), "local_projections": np.full((6, 192), -9)}
    window = assemble_window(bank, [30, 40], pad)
    np.testing.assert_array_equal(window["posfree_global"][:2], bank["initial_global_posfree"][[1, 2]])
    np.testing.assert_array_equal(window["local_projections"][:, :2], bank["local_projections"][[1, 2]].transpose(1, 0, 2))
    self.assertEqual(window["posfree_global"][2, 0, 0], -7)
    self.assertEqual(window["local_projections"][0, 2, 0], -9)
    self.assertEqual(window["valid"].sum(), 2)
    self.assertEqual(window["last_position"], 1)

  def test_position_embedding_is_identified_by_unique_exact_shape(self):
    params = {"Embed_1": {"embedding": np.zeros((100, 192))}, "other": np.zeros((100, 192))}
    self.assertEqual(position_embedding_key(params), ("Embed_1", "embedding"))
    params["ambiguous"] = {"embedding": np.zeros((100, 192))}
    with self.assertRaises(ValueError):
      position_embedding_key(params)


if __name__ == "__main__":
  unittest.main()
