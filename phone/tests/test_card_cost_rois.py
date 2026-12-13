import hashlib
import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ios"))
import training_camp_shadow as shadow


class TestFourHandCostScope(unittest.TestCase):
  def test_crop_batch_does_not_send_next_portrait_pixels_to_digit_model(self):
    constant = types.ModuleType("katacr.build_dataset.constant")
    constant.part3_bbox_params = [
      (.047,.590,.100,.365),(.222,0,.185,.745),(.410,0,.185,.745),
      (.600,0,.185,.745),(.785,0,.185,.745),
    ]
    # Give the misplaced Next ROI an unmistakable white pattern.  It must
    # never reach the cost checkpoint; only the four actual badge ROIs do.
    part3 = np.zeros((200,600,3), np.uint8)
    part3[140:178,44:72] = 255
    captured = []

    def infer(_classifier, images, *, rgb):
      self.assertFalse(rgb)
      captured.extend(images)
      return np.tile([[.01,.02,.03,.94]],(len(images),1))

    corrector = shadow.KnownDeckCardCorrector.__new__(shadow.KnownDeckCardCorrector)
    corrector.cost_classifier = types.SimpleNamespace(idx2elixir={"0":"-1","1":"-2","2":"-3","3":"-4"})
    corrector._model_probabilities = infer
    with mock.patch.dict(sys.modules, {constant.__name__:constant}):
      probabilities = corrector._cost_probabilities(part3,False)
    self.assertEqual(probabilities.shape,(4,5))
    self.assertEqual(len(captured),4)
    self.assertTrue(all(cv2.countNonZero(crop)==0 for crop in captured))


class TestActualCostCheckpointEvidence(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    report = ROOT / "ios/test_out/cost_roi_diagnostic_20261011/diagnostic.json"
    cls.rows = json.loads(report.read_text())

  def test_actual_normal_cards_keep_unique_margin_and_correct_fees(self):
    base = [row for row in self.rows if "cost_capture.png" in row["file"] or "stream_capture.png" in row["file"]]
    self.assertEqual(len(base),2)
    for row in base:
      with self.subTest(file=row["file"]):
        self.assertEqual(hashlib.sha256(Path(row["file"]).read_bytes()).hexdigest(),row["sha256"])
        result = shadow.solve_known_deck_assignment(row["card_probabilities"],row["cost_probabilities"])
        self.assertTrue(result["accepted"])
        self.assertEqual(result["cards"],["musketeer","fireball","cannon","hog-rider","ice-golem"])
        self.assertEqual(result["hand_costs"],[4,3,4,2])
        self.assertGreaterEqual(result["score_margin"],2.0)
        self.assertIsNone(result["next_cost"])
        self.assertIsNone(result["next_cost_confidence"])
        self.assertGreaterEqual(min(result["hand_cost_confidence"]),.5)

  def test_missing_next_cost_does_not_turn_hero_thumbnail_into_a_guess(self):
    row = next(row for row in self.rows if "continuous_v12" in row["file"])
    result = shadow.solve_known_deck_assignment(row["card_probabilities"],row["cost_probabilities"])
    self.assertFalse(result["accepted"])
    self.assertEqual(result["reason"],"assignment_margin_below_threshold")
    self.assertLess(result["score_margin"],2.0)
    self.assertIsNone(result["next_cost"])

  def test_six_stable_frames_have_twenty_four_correct_independent_digit_reads(self):
    stable = [row for row in self.rows if "v14" not in row["file"]]
    self.assertEqual(len(stable),6)
    all_confidences = []
    for row in stable:
      with self.subTest(file=row["file"]):
        if "015_cost" in row["file"] or "016_stream" in row["file"]:
          expected = [4,3,4,2]
        elif "continuous_v12" in row["file"]:
          expected = [2,4,4,1]
        elif "action_002/after" in row["file"]:
          expected = [4,4,1,3]
        else:
          expected = [2,4,1,3]
        probabilities = np.asarray(row["cost_probabilities"])
        self.assertEqual(probabilities.shape,(4,5))
        # Fees come from the digit checkpoint itself, before card identity
        # assignment.  They are not filled from a known card-cost table.
        self.assertEqual(probabilities.argmax(axis=1).tolist(),expected)
        all_confidences.extend(probabilities.max(axis=1).tolist())
    self.assertEqual(len(all_confidences),24)
    self.assertGreaterEqual(min(all_confidences),.916)
    self.assertLess(min(all_confidences),.917)

  def test_real_ice_spirit_wrong_fee_no_longer_forces_wrong_card_identity(self):
    row = next(row for row in self.rows if "v16" in row["file"] and "action_002/after" in row["file"])
    old_costs = [item["probabilities"] for item in row["candidates"] if
      item["y"]==[140,178] and item["half_width"]==14 and item["threshold"]==210 and item["slot"]>0]
    self.assertEqual(np.asarray(old_costs).argmax(axis=1).tolist(),[4,4,2,3])
    wrong = shadow.solve_known_deck_assignment(row["card_probabilities"],old_costs)
    self.assertTrue(wrong["accepted"])
    self.assertEqual(wrong["cards"][3],"ice-golem")
    corrected = shadow.solve_known_deck_assignment(row["card_probabilities"],row["cost_probabilities"])
    self.assertTrue(corrected["accepted"])
    self.assertEqual(corrected["cards"],["the-log","musketeer","fireball","ice-spirit","cannon"])
    self.assertGreater(corrected["hand_cost_confidence"][2],.99)
    self.assertGreater(corrected["score_margin"],11.0)
    self.assertEqual(corrected["min_margin"],2.0)
    self.assertEqual(corrected["min_cost_confidence"],.50)


if __name__ == "__main__":
  unittest.main()
