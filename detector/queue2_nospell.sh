#!/bin/bash
# 2026-11-10 morning: retrain without real frames near spells/abilities (fix detector-2 spell regression)
cd ~/katacr-detector
PY=envs/det/bin/python
R=/home/leyanw2/katacr-detector/data/realset
L=logs/queue2.log
for D in 2 1; do
  N=ft_nospell_d$D
  echo "[$(date -u +%H:%M)] train $N" >> $L
  $PY train_detector_ft.py --detector $D --init weights/detector"$D"_v0.7.13.pt --real-list $R/train_nospell.txt --real-ratio 0.35 --epochs 10 --datasize 6000 --no-val --name $N > logs/$N.log 2>&1
  echo "[$(date -u +%H:%M)] eval $N exit=$?" >> $L
  $PY val_detector.py --detector $D --weights runs/$N/weights/last.pt --out results/"$N"_authorval.json > logs/val_"$N"_authorval.log 2>&1
  $PY val_detector.py --detector $D --weights runs/$N/weights/last.pt --path $R --list test.txt --out results/"$N"_realtest.json > logs/val_"$N"_realtest.log 2>&1
  if [ $D = 2 ]; then
    $PY eval_plays.py --pair d1v1_d2nospell runs/ft_real_d1/weights/last.pt,runs/ft_nospell_d2/weights/last.pt --out results/play_eval_q2a.json > logs/play_eval_q2a.log 2>&1
  fi
  echo "[$(date -u +%H:%M)] done $N" >> $L
done
$PY eval_plays.py --pair nospell_both runs/ft_nospell_d1/weights/last.pt,runs/ft_nospell_d2/weights/last.pt --out results/play_eval_q2b.json > logs/play_eval_q2b.log 2>&1
echo "[$(date -u +%H:%M)] QUEUE2_DONE" >> $L
