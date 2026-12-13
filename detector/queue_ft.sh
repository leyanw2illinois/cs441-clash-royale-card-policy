#!/bin/bash
# Overnight detector fine-tune queue (2026-11-10): both detectors, synthetic + real frames, then evals.
cd ~/katacr-detector
PY=envs/det/bin/python
R=/home/leyanw2/katacr-detector/data/realset
for D in 1 2; do
  W=weights/detector"$D"_v0.7.13.pt
  echo "[$(date -u +%H:%M)] base realtest d$D" >> logs/queue.log
  $PY val_detector.py --detector $D --weights $W --path $R --list test.txt --out results/base_d"$D"_realtest.json > logs/val_base_d"$D"_realtest.log 2>&1
  echo "[$(date -u +%H:%M)] train ft_real_d$D" >> logs/queue.log
  $PY train_detector_ft.py --detector $D --init $W --real-list $R/train.txt --real-ratio 0.35 --epochs 10 --datasize 6000 --no-val --name ft_real_d$D > logs/ft_real_d$D.log 2>&1
  echo "[$(date -u +%H:%M)] eval ft_real_d$D exit=$?" >> logs/queue.log
  $PY val_detector.py --detector $D --weights runs/ft_real_d$D/weights/last.pt --out results/ft_real_d"$D"_authorval.json > logs/val_ft_real_d"$D"_authorval.log 2>&1
  $PY val_detector.py --detector $D --weights runs/ft_real_d$D/weights/last.pt --path $R --list test.txt --out results/ft_real_d"$D"_realtest.json > logs/val_ft_real_d"$D"_realtest.log 2>&1
done
echo "[$(date -u +%H:%M)] QUEUE_DONE" >> logs/queue.log
