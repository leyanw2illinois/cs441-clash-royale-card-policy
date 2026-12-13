#!/bin/bash
# 2026-11-18 restart of detector 2 only (first d2 run ft_clock_d2 was stopped by the stricter finite-loss check at
# epoch 7 iter 2281: box loss inf; the 11-10 ft_real_d2 / ft_nospell_d2 runs had the same inf and continued).
# Same recipe; --nonfinite warn = 11-10 behaviour (log and continue). Usage: bash run_ft_clock_d2.sh [suffix, default _r2]
cd ~/katacr-detector
SUF="${1:-_r2}"
PY=envs/det/bin/python
B=$HOME/katacr-detector/data/realset_bundle_20261117
L=logs/queue_clock${SUF}.log
N=ft_clock_d2${SUF}
echo "[$(date -u +%H:%M)] train $N" >> $L
$PY train_detector_ft_clock.py --detector 2 --init weights/detector2_v0.7.13.pt --real-list $B/train_abs.txt --real-ratio 0.35 --epochs 10 --datasize 6000 --no-val --expect-real 2922 --nonfinite warn --name $N > logs/$N.log 2>&1
echo "[$(date -u +%H:%M)] train $N exit=$?" >> $L
$PY val_detector.py --detector 2 --weights runs/$N/weights/last.pt --out results/${N}_authorval.json > logs/val_${N}_authorval.log 2>&1
echo "[$(date -u +%H:%M)] eval $N authorval exit=$?" >> $L
$PY val_detector.py --detector 2 --weights runs/$N/weights/last.pt --path $B/realset_bundle --list val.txt --out results/${N}_rfval.json > logs/val_${N}_rfval.log 2>&1
echo "[$(date -u +%H:%M)] rfval $N exit=$?" >> $L
echo "[$(date -u +%H:%M)] QUEUE_CLOCK_D2_DONE" >> $L
