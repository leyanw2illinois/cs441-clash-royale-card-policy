#!/bin/bash
# 2026-11-18 ft_clock: same recipe as queue_ft.sh (11-10), real-frame set = realset_bundle_20261117 train (2,922 frames).
# Usage: bash run_ft_clock.sh [suffix]   (suffix for a restart, e.g. _r2; never reuses an existing run dir)
cd ~/katacr-detector
SUF="${1:-}"
PY=envs/det/bin/python
B=$HOME/katacr-detector/data/realset_bundle_20261117
L=logs/queue_clock${SUF}.log
for D in 1 2; do
  W=weights/detector"$D"_v0.7.13.pt
  N=ft_clock_d$D${SUF}
  if [ -f runs/$N/weights/last.pt ] && grep -q TRAIN_DONE logs/$N.log 2>/dev/null; then echo "[$(date -u +%H:%M)] skip $N (done)" >> $L; continue; fi
  echo "[$(date -u +%H:%M)] train $N" >> $L
  $PY train_detector_ft_clock.py --detector $D --init $W --real-list $B/train_abs.txt --real-ratio 0.35 --epochs 10 --datasize 6000 --no-val --expect-real 2922 --name $N > logs/$N.log 2>&1
  echo "[$(date -u +%H:%M)] train $N exit=$?" >> $L
  $PY val_detector.py --detector $D --weights runs/$N/weights/last.pt --out results/${N}_authorval.json > logs/val_${N}_authorval.log 2>&1
  echo "[$(date -u +%H:%M)] eval $N authorval exit=$?" >> $L
done
for D in 1 2; do
  for M in base ft_real ft_clock; do
    case $M in base) WW=weights/detector"$D"_v0.7.13.pt;; ft_real) WW=runs/ft_real_d$D/weights/last.pt;; ft_clock) WW=runs/ft_clock_d$D${SUF}/weights/last.pt;; esac
    O=results/${M}_d$D${SUF}_rfval.json
    [ -f $O ] && continue
    $PY val_detector.py --detector $D --weights $WW --path $B/realset_bundle --list val.txt --out $O > logs/val_${M}_d$D${SUF}_rfval.log 2>&1
    echo "[$(date -u +%H:%M)] rfval $M d$D exit=$?" >> $L
  done
done
echo "[$(date -u +%H:%M)] QUEUE_CLOCK_DONE" >> $L
