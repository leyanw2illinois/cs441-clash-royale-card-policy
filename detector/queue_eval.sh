#!/bin/bash
# after queue_ft.sh: play-level held-out score, old vs new detector pairs
cd ~/katacr-detector
until grep -q QUEUE_DONE logs/queue.log 2>/dev/null; do sleep 60; done
until [ -f data/play_eval/plays.json ]; do sleep 60; done
envs/det/bin/python eval_plays.py --pair base weights/detector1_v0.7.13.pt,weights/detector2_v0.7.13.pt --pair ft_real runs/ft_real_d1/weights/last.pt,runs/ft_real_d2/weights/last.pt --pair ft_d1_only runs/ft_real_d1/weights/last.pt,weights/detector2_v0.7.13.pt --out results/play_eval.json > logs/play_eval.log 2>&1
echo "[$(date -u +%H:%M)] PLAY_EVAL_DONE" >> logs/queue.log
