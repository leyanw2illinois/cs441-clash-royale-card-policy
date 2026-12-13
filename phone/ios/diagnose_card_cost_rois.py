"""Offline-only compare digit crops against the existing cost checkpoint."""

from __future__ import annotations

import json
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np


SOURCE_ROOT = Path("/Users/leyanwang/tools/KataCR")
sys.path.insert(0, str(SOURCE_ROOT))
IOS_DIR = Path(__file__).resolve().parent
sys.path.append(str(IOS_DIR))
import training_camp_shadow as shadow


def run():
  from katacr.classification.predict import CardClassifier
  from katacr.classification.elixir.predict import ElixirClassifier
  from katacr.build_dataset.utils.split_part import process_part
  from katacr.build_dataset.constant import part3_bbox_params

  output = IOS_DIR / "test_out/cost_roi_diagnostic_20261011"
  output.mkdir(exist_ok=True)
  card = CardClassifier(Path("/Users/leyanwang/tools/KataCR-mac-checkpoints/CardClassification-checkpoints"))
  cost = ElixirClassifier(Path("/Users/leyanwang/tools/KataCR-mac-checkpoints/ElixirClassification-checkpoints"))
  corrector = shadow.KnownDeckCardCorrector(card, cost)
  files = [
    IOS_DIR / "test_out/base_deck_experiment_20261011/bridge/out/015_cost_capture.png",
    IOS_DIR / "test_out/base_deck_experiment_20261011/bridge/out/016_stream_capture.png",
    IOS_DIR / "test_out/training_camp_base_v14_20261011/trainer_ocr_2.png",
    IOS_DIR / "test_out/training_camp_live_continuous_v12/action_002/before.png",
    IOS_DIR / "test_out/training_camp_base_v16_20261011/action_001/after.png",
    IOS_DIR / "test_out/training_camp_base_v16_20261011/action_002/before.png",
    IOS_DIR / "test_out/training_camp_base_v16_20261011/action_002/after.png",
  ]
  rows = []
  for path in files:
    image = cv2.imread(str(path))
    part3 = process_part(image, 3)
    tag = "_".join(path.parts[-3:]).replace(".png","")
    gray = cv2.cvtColor(part3, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(str(output / (tag + "_part3.png")), part3)
    corrector.process_part3(part3)
    base = dict(corrector.last_diagnostics)
    card_probabilities, _labels, _empty = corrector._card_probabilities(part3, False)
    cost_probabilities = corrector._cost_probabilities(part3, False)
    for index, box in enumerate(part3_bbox_params):
      center = round(600 * (box[0] + box[2] / 2))
      crop = gray[140:178, center-14:center+14]
      cv2.imwrite(str(output / f"{tag}_{index}_original.png"), crop)
      cv2.imwrite(str(output / f"{tag}_{index}_original_binary.png"), cv2.threshold(crop,210,255,cv2.THRESH_BINARY)[1])
    candidates = []
    crops = []
    for y1, y2 in ((134,174),(138,178),(140,178),(140,182),(142,182),(144,184),(146,186),(148,188)):
      for half_width in (10,12,14,16,18):
        for threshold in (180,190,200,210,220,230):
          for index, box in enumerate(part3_bbox_params):
            center = round(600 * (box[0]+box[2]/2))
            crop = gray[y1:y2,center-half_width:center+half_width]
            crops.append(cv2.threshold(crop,threshold,255,cv2.THRESH_BINARY)[1])
            candidates.append({"y":[y1,y2],"half_width":half_width,"threshold":threshold,"slot":index})
    raw = corrector._model_probabilities(cost,crops,rgb=False)
    for item, probability in zip(candidates,raw):
      mapped = np.zeros(5)
      for raw_index, value in enumerate(probability):
        digit = abs(int(cost.idx2elixir[str(raw_index)]))
        if 1<=digit<=4: mapped[digit] += float(value)
      item.update(pred=int(mapped.argmax()),confidence=float(mapped.max()),probabilities=mapped.tolist())
    next_crops, next_candidates = [], []
    full_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = image.shape[:2]
    for center_x in (.093,.095,.097):
      for x_half in (.012,.016,.020):
        for y1,y2 in ((.950,.975),(.954,.976),(.956,.977),(.958,.975),(.960,.978)):
          for threshold in (180,190,200,210,220,230):
            crop = full_gray[round(height*y1):round(height*y2),round(width*(center_x-x_half)):round(width*(center_x+x_half))]
            next_crops.append(cv2.threshold(crop,threshold,255,cv2.THRESH_BINARY)[1])
            next_candidates.append({"center_x":center_x,"x_half":x_half,"y":[y1,y2],"threshold":threshold})
    raw = corrector._model_probabilities(cost,next_crops,rgb=False)
    for item, probability in zip(next_candidates,raw):
      mapped = np.zeros(5)
      for raw_index, value in enumerate(probability):
        digit = abs(int(cost.idx2elixir[str(raw_index)]))
        if 1<=digit<=4: mapped[digit] += float(value)
      item.update(pred=int(mapped.argmax()),confidence=float(mapped.max()),probabilities=mapped.tolist())
    rows.append({
      "file":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
      "shape":list(image.shape),"original":base,
      "card_probabilities":card_probabilities.tolist(),
      "cost_probabilities":cost_probabilities.tolist(),
      "candidates":candidates,"next_candidates":next_candidates,
    })
  (output / "diagnostic.json").write_text(json.dumps(rows,indent=2))
  print(json.dumps([{**{key: row[key] for key in ("file","shape")},"original":row["original"]} for row in rows],indent=2))


if __name__ == "__main__":
  run()
