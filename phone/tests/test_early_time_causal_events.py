import copy
import json
import unittest

from ios.early_time_causal_events import author_override_window, author_rotation_events, row_order_sha256


class EarlyTimeCausalEventTests(unittest.TestCase):
  vocabulary = {"empty": 1, "cannon": 0, "fireball": 2, "hog-rider": 3,
                "ice-golem": 4, "ice-spirit": 5, "musketeer": 7, "skeletons": 8}

  def replay(self):
    before = [3, 0, 7, 4, 5]
    after = [8, 3, 7, 4, 5]
    cards = [before[:] for _ in range(8)] + [after[:] for _ in range(5)]
    actions = [{"card_id": 0, "xy": None} for _ in cards]
    actions[3] = {"card_id": 1, "xy": [4., 20.]}
    return {"state": [{"cards": c} for c in cards], "action": actions}

  def test_two_source_frames_not_backfilled_successor_define_confirmation(self):
    replay = self.replay()
    snapshot = copy.deepcopy(replay)
    event = author_rotation_events(replay, self.vocabulary)[4]
    self.assertTrue(event["confirmed"])
    self.assertEqual(event["confirmation_index"], 9)
    self.assertEqual(event["source_reference_time"], .6)
    self.assertEqual(event["memory_source_time"], 1.6)
    self.assertEqual(event["confirmation_time"], 1.8)
    self.assertFalse(event["xy_verified"])
    self.assertFalse(event["independent_manual_truth"])
    self.assertEqual(replay, snapshot)

  def test_future_confirmation_values_are_not_exposed_even_masked(self):
    events = author_rotation_events(self.replay(), self.vocabulary)
    early = author_override_window({"anchor": 8, "indices": [3, 4, 7, 8]}, events)
    self.assertFalse(early["verified"].any())
    self.assertEqual(early["source_times"].sum(), 0)
    self.assertEqual(early["confirmation_times"].sum(), 0)
    self.assertEqual(early["card_ids"][1], -1)
    late = author_override_window({"anchor": 9, "indices": [3, 4, 8, 9]}, events)
    self.assertTrue(late["verified"][1])
    self.assertEqual(late["card_ids"][1], 0)
    self.assertEqual(late["source_times"][1], 1.6)
    self.assertFalse(late["xy_verified"].any())
    self.assertEqual(late["xy"].sum(), 0)

  def test_first_wrong_stable_replacement_cannot_be_rescued_by_later_match(self):
    replay = self.replay()
    for index in (5, 6):
      replay["state"][index]["cards"] = [8, 2, 7, 4, 5]
    event = author_rotation_events(replay, self.vocabulary)[4]
    self.assertFalse(event["confirmed"])
    self.assertEqual(event["reason"], "first_replacement_not_old_next")

  def test_next_same_slot_annotation_blocks_later_unrelated_rotation(self):
    replay = self.replay()
    replay["action"][7] = {"card_id": 1, "xy": [5, 20]}
    event = author_rotation_events(replay, self.vocabulary)[4]
    self.assertFalse(event["confirmed"])
    self.assertIn("before_next_same_slot", event["reason"])

  def test_other_slot_change_during_interval_rejects_even_if_it_later_returns(self):
    replay = self.replay()
    replay["state"][5]["cards"][2] = 2
    event = author_rotation_events(replay, self.vocabulary)[4]
    self.assertFalse(event["confirmed"])
    self.assertIn("intervening_other", event["reason"])

  def test_unstable_pre_or_post_next_is_unknown_not_guessed(self):
    replay = self.replay()
    replay["state"][2]["cards"][0] = 8
    self.assertFalse(author_rotation_events(replay, self.vocabulary)[4]["confirmed"])
    replay = self.replay()
    replay["state"][9]["cards"][0] = 2
    event = author_rotation_events(replay, self.vocabulary)[4]
    self.assertFalse(event["confirmed"])
    self.assertIn("post_hand_or_next", event["reason"])

  def test_row_binding_includes_full_absolute_source_order(self):
    a = {"cohort": "author", "episode": "e", "anchor": 8, "mode": "dense", "indices": [4, 5, 6, 8]}
    b = {**a, "indices": [3, 5, 6, 8]}
    self.assertNotEqual(row_order_sha256([a]), row_order_sha256([b]))
    self.assertNotEqual(row_order_sha256([a, b]), row_order_sha256([b, a]))

  def test_real_numpy_xy_source_reference_is_strict_json_serializable(self):
    import numpy as np
    replay = self.replay()
    replay["action"][3]["xy"] = np.asarray([4.25, 20.5], dtype=np.float32)
    events = author_rotation_events(replay, self.vocabulary)
    self.assertEqual(events[4]["xy_reference"], [4.25, 20.5])
    self.assertIsInstance(events[4]["xy_reference"], list)
    serialized = json.dumps(events, allow_nan=False)
    decoded = json.loads(serialized)
    self.assertEqual(decoded["4"]["xy_reference"], [4.25, 20.5])
    self.assertFalse(decoded["4"]["xy_verified"])


if __name__ == "__main__":
  unittest.main()
