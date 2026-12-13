# Detector data: public Roboflow set

## Source and license

- Dataset: "Clash royale" by InkGamesArrow, version v27 (2026-11-11), Roboflow Universe:
  https://universe.roboflow.com/inkgamesarrow/clash-royale-ddiwe
- License: CC BY 4.0. Credit the author in the report if it is used.
- Do not redistribute the images. They are Clash Royale screenshots (Supercell content).

## Download

- Downloaded on 2026-11-14 as a YOLOv8 zip, 423 MB.
- Unpacked to `/Users/leyanwang/tools/datasets/roboflow_inkgames_v27`. This is outside Google Drive so it is not synced.

## Contents

- 2,018 full-screen iPhone frames at 1125×2436 (train 1,816 / valid 141 / test 61).
- 297 classes and 21,573 objects. 13,384 of the objects are polygons, which can serve as masks for cut-outs.
- Class prefixes: `E` = enemy, `O` = own, `EV` = evolution, `Hero` = hero.

## Files

| File | What it is |
|---|---|
| `rf_count.py` | Per-class object, polygon and image counts. Output: `roboflow_inkgames_v27_counts.json` |
| `rf_sheet.py` | Contact sheet of polygon cut-outs for chosen classes |
| `roboflow_classmap.py` | Map from the 297 Roboflow classes to KataCR's 155. Output: `roboflow_inkgames_v27_classmap.json` |

## Class map rules

- An evolution maps to KataCR's `-evolution` class when KataCR has one, otherwise to the base class.
- A hero maps to the base class.
- A card released after 2024 maps to `null` (`new_card: true`).
- Entries with `review: true` are guesses. For example, `Larry` is mapped to skeleton.
- About 93% of the objects map to an existing KataCR class.

## Baseline: live detector on this data (2026-11-14)

What was run:
- `eval_detector_roboflow.py` ran the live detector (author `detector1/2_v0.7.13`, built exactly like `LiveModelRuntime`, ByteTrack off, same arena crop) on the 1,408 full-screen iPhone frames with aspect ratio 2.16. The other 610 frames are crops or other devices and were skipped.
- `score_detector_roboflow.py` scored it on units only: towers, bars and UI are excluded.
- Raw predictions are in `/Users/leyanwang/tools/datasets/eval_out/det_v0713_inkgames_v27.jsonl`. Summaries are in `eval_v0713_conf050.json` and `eval_v0713_conf025.json`.

How a label is scored:
- **found**: a predicted unit box overlaps it with IoU ≥ 0.3.
- **card**: the predicted base card is right (an `-evolution` suffix is ignored).
- **side**: the predicted side is right.

Enemy side, confidence ≥ 0.5 (bracketed numbers are 95% intervals):

| Labels | n | Found | Card right | Card + side right |
|---|---|---|---|---|
| Normal units, same cards as the evolutions and heroes | 1,455 | 0.71 | 0.67 [0.65, 0.70] | 0.63 |
| Evolution units | 142 | 0.33 | 0.20 [0.14, 0.27] | 0.19 |
| Hero units | 95 | 0.14 | 0.02 [0.01, 0.07] | 0.02 |
| Post-2024 cards | 367 | 0.12 | 0.00 | 0.00 |

Notes:
- At confidence ≥ 0.25, more boxes are found (evolution 0.54, hero 0.39), but the card is still wrong: evolution 0.23, hero 0.07.
- KataCR has its own class for 94 of the evolution labels; on those it gets the exact class 40% of the time. The barbarian and firecracker evolutions are fine. The witch, mega knight, wizard and dart goblin evolutions, and every hero, are almost never recognised.
- Own-side normal units score lower and unevenly (card right 0.39). Fisherman, furnace and royal giant are near 0. Skins or the labelling convention may be the cause; this has not been checked. The enemy side is the cleaner comparison.

## Add-on detector v1: results (2026-11-14)

What it is:
- A small YOLOv8-s that only detects evolution and hero units, trained with `addon_*.py` (see `FINETUNE_PLAN.md`).
- It is appended as a third model to the two original detectors in `ComboDetector`.
- Weights: `/Users/leyanwang/tools/KataCR-retrained-checkpoints/detector_addon_v1_20261114/addon_v1_best.pt` (sha256 `90b13744…`).

Test set:
- 282 held-out frames, split by source group, so none of their groups were used for training or pasting.
- Old = the two original detectors. New = the same two plus the add-on.
- Same scoring as above: confidence ≥ 0.5, IoU ≥ 0.3, card judged on its base name.
- Paired: the same labels are scored under both setups, and McNemar's test is exact.

| Labels | n | Old card right | New card right | Gained | Lost | McNemar p |
|---|---|---|---|---|---|---|
| Enemy evolution + hero | 52 | 0.04 | **0.31** | 14 | 0 | 0.0001 |
| Evolution + hero, both sides | 81 | 0.06 | **0.31** | 20 | 0 | 2e-6 |
| Enemy normal units | 471 | 0.70 | 0.70 | 0 | 1 | 1 |
| Own normal units | 475 | 0.37 | 0.37 | 2 | 3 | 1 |

By group, enemy side, old → new:
- Evolution: 0.07 → 0.31 (n = 29).
- Hero: 0.00 → 0.30 (n = 23).
- At confidence ≥ 0.25: evolution 0.34, hero 0.30.

Per class, held-out test labels, new card right / n:
- **Learned:** hero knight 9/10 (both sides), witch evolution 3/3, hero tombstone 3/3.
- **Partly learned:** wizard evolution 1/2, mega knight evolution 1/3, hero musketeer 1/3.
- **Still missed:** evolved minion 0/11, hero wizard 0/6, hero valkyrie 0/5, electro giant evolution 0/5, firecracker evolution 1/6. These had few or no training cut-outs.

Normal labels that the add-on spoils:
- 4 in total.
- 3 balloons or battle rams were overridden by a confident royal giant evolution or goblin giant box.

Training Camp false positives (`addon_fp_check.py`, 129 held-out frames with no evolutions or heroes):
- 0.023 add-on boxes per frame at conf ≥ 0.5, which is 3 boxes in 3 frames.
- The boxes were read as mini pekka, goblin and executioner.
- Add-on classes are base card names, so a correct read of a normal unit (the executioner box looks like one) does no harm.

Speed on the Mac (MPS), median per frame:
- Old: 199 ms. New: 249 ms, so +50 ms; p90 is +60 ms.
- This is within the 60 ms budget in the plan.

Verdict:
- All four adoption checks pass.
- The gain is real but partial: roughly 1 in 3 evolution or hero units is now named correctly, instead of almost none.
- Summaries: `eval_test_old_conf0.5.json`, `eval_test_addon_conf0.5.json` (and the `0.25` versions), `eval_addon_v1_phone_fp.json`.
- Raw predictions: `~/tools/datasets/eval_out/test_{old,addon}.jsonl`.
