set -ex
cd ~/katacr-reproduction/detector_addon
PY=~/katacr-reproduction/envs/det/bin/python
export PYTHONPATH=~/katacr-reproduction/KataCR
[ -d data/images/part2/gen ] || $PY data/addon_paste.py --root data --n 4000 --seed 0
$PY data/addon_train.py --root data --model yolov8s.yaml --weights yolov8s.pt --epochs 40 --patience 10 --batch 16 --workers 8 --device 0 --project ~/katacr-reproduction/detector_addon/runs --name addon_v1
