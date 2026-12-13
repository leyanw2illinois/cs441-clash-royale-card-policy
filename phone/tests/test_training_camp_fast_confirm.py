import copy
import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ios"))
import training_camp_fast_confirm as fast


PRE_CARDS = ["skeletons", "the-log", "musketeer", "fireball", "hog-rider"]


def recognized_rotation():
  return {
    "time": 12,
    "cards": ["ice-golem", "the-log", "musketeer", "fireball", "skeletons"],
    "elixir": 6,
    "card_correction": {
      "schema": fast.shadow.CARD_CORRECTION_SCHEMA,
      "accepted": True,
      "reason": "accepted",
      "cards": ["ice-golem", "the-log", "musketeer", "fireball", "skeletons"],
      "hand_costs": [2, 4, 4, 1],
      "hand_cost_confidence": [.99, .99, .99, .99],
      "raw_empty_probability": [.001] * 5,
      "hand_score_margin": 3.0,
      "min_margin": 2.0,
      "min_cost_confidence": .50,
    },
  }


class TestFastRotationEvidence(unittest.TestCase):
  def test_actual_v12_rotated_hand_and_badges_are_accepted(self):
    events = ROOT / "ios/test_out/training_camp_live_continuous_v12/events.jsonl"
    rows = [json.loads(line) for line in events.read_text().splitlines()]
    after = next(row for row in rows if row.get("frame_id") == 221)
    # This is the real post-Hog hand later sent into the policy, not fabricated
    # identities taken from a successful tap HTTP response.
    info = {
      "time": after["game_time"], "cards": after["cards"],
      "elixir": after["elixir"], "card_correction": after["card_correction"],
    }
    accepted, proof = fast.validate_fast_rotation(
      info, pre_cards=PRE_CARDS, selected_slot=4,
    )
    self.assertIsNotNone(accepted)
    self.assertTrue(proof["checks"]["played_slot_matches_original_next"])
    self.assertEqual(proof["hand_costs"], [2, 4, 4, 1])
    self.assertEqual(accepted["cards"][1:], PRE_CARDS[1:4] + [PRE_CARDS[0]])

  def test_actual_v12_empty_animation_and_hero_ambiguity_need_full_fallback(self):
    result_file = ROOT / "ios/test_out/training_camp_live_continuous_v12/action_002/result.json"
    rows = json.loads(result_file.read_text())["verification"]
    # Every saved raw classifier result is either an empty transition or lacks
    # a unique identity assignment for the new Hero Ice Golem artwork.  A fast
    # path must not turn expected fees/art changes alone into recognized IDs.
    candidates = [row["diagnostics"] for row in rows if "diagnostics" in row]
    self.assertGreaterEqual(len(candidates), 3)
    for candidate in candidates:
      info = {
        "time": 20, "elixir": 8,
        "card_correction": candidate["card_correction"],
      }
      accepted, proof = fast.validate_fast_rotation(
        info,
        pre_cards=["ice-golem", "the-log", "musketeer", "fireball", "skeletons"],
        selected_slot=4,
      )
      self.assertIsNone(accepted)
      self.assertFalse(proof["accepted"])

  def test_wrong_same_cost_card_identity_is_rejected(self):
    info = recognized_rotation()
    info["card_correction"]["cards"][4] = "ice-spirit"
    accepted, proof = fast.validate_fast_rotation(info, pre_cards=PRE_CARDS, selected_slot=4)
    self.assertIsNone(accepted)
    self.assertFalse(proof["checks"]["played_slot_matches_original_next"])
    self.assertTrue(proof["checks"]["all_four_costs_match"])

  def test_unchanged_hand_and_art_only_evidence_are_rejected(self):
    info = recognized_rotation()
    info["card_correction"]["cards"] = list(PRE_CARDS)
    info["hand_art_similarity"] = [.999, .999, .999, .01]
    accepted, proof = fast.validate_fast_rotation(info, pre_cards=PRE_CARDS, selected_slot=4)
    self.assertIsNone(accepted)
    self.assertFalse(proof["checks"]["played_slot_matches_original_next"])

  def test_any_bad_cost_or_empty_portrait_rejects_recognized_rotation(self):
    for key, index, value in (
      ("hand_costs", 3, 3),
      ("hand_cost_confidence", 1, .49),
      ("raw_empty_probability", 4, .20),
    ):
      with self.subTest(key=key):
        info = recognized_rotation()
        info["card_correction"][key][index] = value
        accepted, _proof = fast.validate_fast_rotation(info, pre_cards=PRE_CARDS, selected_slot=4)
        self.assertIsNone(accepted)

  def test_next_only_margin_ambiguity_requires_strong_hand_margin(self):
    info = recognized_rotation()
    correction = info["card_correction"]
    correction.update(accepted=False, reason="assignment_margin_below_threshold")
    accepted, _proof = fast.validate_fast_rotation(info, pre_cards=PRE_CARDS, selected_slot=4)
    self.assertIsNotNone(accepted)
    correction["hand_score_margin"] = 1.99
    accepted, _proof = fast.validate_fast_rotation(info, pre_cards=PRE_CARDS, selected_slot=4)
    self.assertIsNone(accepted)

  def test_no_cost_assignment_or_weakened_thresholds_cannot_be_repaired(self):
    for change in (
      {"accepted": False, "reason": "no_unique_cost_compatible_assignment"},
      {"min_margin": .1},
      {"min_cost_confidence": .1},
    ):
      with self.subTest(change=change):
        info = recognized_rotation()
        info["card_correction"].update(change)
        accepted, _proof = fast.validate_fast_rotation(info, pre_cards=PRE_CARDS, selected_slot=4)
        self.assertIsNone(accepted)

  def test_invalid_timer_elixir_or_reused_next_is_rejected(self):
    for change in ({"time": float("inf")}, {"time": 301}, {"elixir": None}, {"elixir": 11}):
      with self.subTest(change=change):
        info = recognized_rotation()
        info.update(change)
        accepted, _proof = fast.validate_fast_rotation(info, pre_cards=PRE_CARDS, selected_slot=4)
        self.assertIsNone(accepted)
    info = recognized_rotation()
    info["card_correction"]["cards"][0] = PRE_CARDS[0]
    accepted, proof = fast.validate_fast_rotation(info, pre_cards=PRE_CARDS, selected_slot=4)
    self.assertIsNone(accepted)
    self.assertFalse(proof["checks"]["next_card_changed"])


class TestFastReadDoesNotAdvanceArena(unittest.TestCase):
  def test_reads_only_two_crops_classifier_and_ocr(self):
    crops = types.ModuleType("katacr.build_dataset.utils.split_part")
    requested = []
    parts = {1: np.ones((48, 97, 3), np.uint8), 3: np.ones((200, 600, 3), np.uint8)}

    def crop(_frame, part):
      requested.append(part)
      return parts[part]

    crops.process_part = crop

    class Corrector:
      expected_hand = tuple(PRE_CARDS[1:])
      last_diagnostics = copy.deepcopy(recognized_rotation()["card_correction"])
      def process_part3(self, part, pil):
        self.part = part
        return recognized_rotation()["cards"]

    class OCR:
      def process_part1(self, _part, pil): return 12
      def process_part3_elixir(self, _part, pil): return 6

    corrector = Corrector()
    with mock.patch.dict(sys.modules, {crops.__name__: crops}):
      info, timing = fast.read_fast_hand(
        np.ones((2796, 1290, 3), np.uint8), corrector=corrector, ocr=OCR(),
      )
    self.assertEqual(requested, [1, 3])
    self.assertEqual(corrector.expected_hand, tuple(PRE_CARDS[1:]))
    self.assertIs(corrector.part, parts[3])
    self.assertEqual(info["time"], 12)
    self.assertEqual(info["elixir"], 6)
    self.assertFalse(timing["arena_updated"])
    self.assertFalse(timing["policy_observation_added"])
    self.assertGreaterEqual(timing["total_ms"], 0)


class TestIndependentConfirmationFrames(unittest.TestCase):
  @staticmethod
  def captured(frame_id, timestamp):
    return types.SimpleNamespace(frame_id=frame_id, captured_monotonic=timestamp)

  def test_two_different_fresh_frames_are_required(self):
    streak = fast.FastHandStreak(PRE_CARDS, 4)
    first, proof1 = streak.observe(self.captured(100, 10.0), recognized_rotation(), now=10.1)
    self.assertIsNone(first)
    self.assertEqual(proof1["stable_confirmation_frames"], 1)
    second, proof2 = streak.observe(self.captured(101, 10.2), recognized_rotation(), now=10.3)
    self.assertIsNotNone(second)
    self.assertEqual(proof2["stable_confirmation_frames"], 2)

  def test_replayed_stale_or_unusable_read_resets_streak(self):
    cases = [
      (self.captured(100, 10.2), recognized_rotation(), 10.3),
      (self.captured(101, 10.0), recognized_rotation(), 10.3),
      (self.captured(101, 10.2), recognized_rotation(), 11.3),
      (self.captured(101, 10.2), {"time": 12}, 10.3),
    ]
    for captured, info, now in cases:
      with self.subTest(frame=captured, now=now):
        streak = fast.FastHandStreak(PRE_CARDS, 4)
        streak.observe(self.captured(100, 10.0), recognized_rotation(), now=10.1)
        accepted, proof = streak.observe(captured, info, now=now)
        self.assertIsNone(accepted)
        self.assertEqual(proof["stable_confirmation_frames"], 0)
        accepted, proof = streak.observe(self.captured(102, 11.4), recognized_rotation(), now=11.5)
        self.assertIsNone(accepted)
        self.assertEqual(proof["stable_confirmation_frames"], 1)


if __name__ == "__main__":
  unittest.main()
