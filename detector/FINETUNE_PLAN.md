# Plan: teach the detector evolutions and heroes (2026-11-14)

Status (2026-11-14): v1 trained and tested. Results are in README.md, "Add-on detector v1: results".

## What the code allows

- The author trained `detector1/2_v0.7.13` only on synthetic frames. The generator pastes sprite cut-outs from the KataCR segment dataset onto arena backgrounds (`katacr/yolov8/custom_dataset.py`, `build_dataset/generator.py`). We do not have that dataset. It is over 1 GB and its download is not approved.
- `ComboDetector.infer` runs every detector in its list and merges all boxes with one class-agnostic NMS (IoU 0.6). The highest-confidence box wins. A third detector therefore needs no change to the merge code.
- On the Mac the two large detectors take about 187 ms per frame (median over the 1,408 test frames).

## Recommended approach: a small add-on detector

Train a third, small detector (YOLOv8-s, or YOLOv8-m if s is too weak) that only finds evolution and hero units. Leave the two original detectors untouched.

- **Class names.** Each add-on class uses an existing KataCR name: the `-evolution` class when KataCR has one, otherwise the base card. A hero knight is labelled `knight`. Normal units are left unlabelled, so the add-on learns them as background and fires only on the special variants. Downstream code and the event policy see ordinary KataCR names; nothing else changes.
- **Merging.** When the original detectors put a wrong box on a hero (for example mega knight evolution read as skeleton king), the add-on's confident box replaces it through the existing NMS.
- **Why not retrain the two big detectors?** That would need the segment dataset download, many more GPU hours, and it risks forgetting the 155 classes that work today. The add-on cannot make those classes worse. It can only add or replace boxes, and that is measured below.
- **Post-2024 cards** (Royal Knight, Boss Bandit, Goblin Demolisher, Rune Giant, Spirit Empress and others) are left out of phase 1. KataCR has no class for them, and the event policy cannot use them. They can be a phase 2 with new class names.

## Data

| Source | Use |
|---|---|
| Roboflow v27, 1,408 full-screen frames | Arena-cropped to 576×896 exactly like live; evolution and hero labels converted to KataCR names and side. Training backgrounds and positives. |
| Polygon cut-outs of evolutions and heroes (about 540 objects, both sides) | Copy-paste augmentation: pasted onto training frames at random positions, flips and small scale changes, about 2–4 per frame. Bad cut-outs (about 1 in 8) are dropped by hand from the contact sheets first. |
| The user's own Training Camp frames (`~/tools/KataCR-phone-data`) | Extra backgrounds, and a false-positive check: they contain no evolutions or heroes. |

Split, made before any training:
- Frames are grouped by source (same video uuid; neighbouring `IMG_` numbers) so near-duplicate frames never fall on both sides of the split.
- About 20% of the groups are held out as the test set. Every evolution or hero class with at least 5 objects gets at least one test example.
- Cut-outs used for pasting come only from training groups.

## Training

- Init from COCO `yolov8s.pt`, or from the author's detector backbone if loading works cleanly.
- Image size 896 (576×896, `rect` like the author), about 40 epochs over roughly 5,000 pasted frames per epoch, early stop on the held-out validation groups.
- Where: the NCSA H200 slice, if PyTorch and `ultralytics==8.1.24` can be set up there. The Mac (MPS) is a fallback; it is slower but needs no upload.
- Expected GPU time: about 2–4 hours.

## How it will be judged

Done with `score_detector_roboflow.py` on the held-out groups only, old combo (2 detectors) vs new combo (2 + add-on):

1. Enemy evolution and hero card-right recall. Baseline on all frames: 0.20 and 0.02. It will be re-measured on the test groups first, so the comparison is on the same frames.
2. Normal units must not get worse: enemy "normal, same cards" card-right stays within its confidence interval.
3. False positives: add-on boxes per frame on the user's Training Camp frames, which should be close to 0.
4. Speed: combo time per frame on the Mac. Budget: under 60 ms extra.

Adopted only if 1 improves clearly and 2–4 hold. In the live script it would be an opt-in flag, off by default.

## Steps and approvals

| Step | Where | Needs your OK |
|---|---|---|
| 1. Clean cut-outs, build the grouped split and the arena-crop training set | Mac | No (local, read-only on the original weights) |
| 2. Upload the derived training set (crops and cut-outs, about 150 MB) to the server | NCSA | **Yes** |
| 3. Install `ultralytics==8.1.24` and PyTorch into a user env on the server, if missing | NCSA | **Yes** |
| 4. Train the add-on, then score it on the held-out groups | NCSA | Covered by 2–3 |
| 5. Download the add-on weights (about 20–50 MB) to the Mac and run the 4 checks above | Mac | **Yes** (download) |
| 6. Try it live in Training Camp | iPhone | **Yes**, separately |

## Caveats

- The test set is public data, not self-collected. In the report it can only support the perception analysis; the final evaluation still has to use our own data.
- Many classes have very few examples (fewer than 10 for most evolutions). Expect gains mainly on hero knight, witch, inferno dragon, executioner, mega knight and wizard evolutions, hero musketeer, valkyrie, goblin, ice golem and mini pekka. The rest are reported per class with their tiny n.
- Hero units become their base card. The policy cannot tell a hero knight from a normal one, which matches how it was trained.
- Credit "Clash royale" by InkGamesArrow (CC BY 4.0) in the report. The images are not redistributed.
