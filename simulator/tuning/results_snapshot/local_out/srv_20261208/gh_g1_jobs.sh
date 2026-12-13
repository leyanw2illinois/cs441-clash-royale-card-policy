#!/bin/bash
# Ghost evaluation G1 (exploratory, 2026-12-08): 75 held-out human opponents of Hog 2.6 replayed as ghosts, 4 reps each,
# same seeds for both models (seed0 440300), no phone limits (lock 1.0, perfect opponent-play info).
# Main table = games with delivered/(delivered+dropped) at least 0.95; primary metrics crown diff and tower HP diff.
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
nice -n 19 $PY -u gh_run.py --name g1_pre_v3_t080 --card pre_v3 --tau 0.08 --deck hog26 --ghosts 75 --reps 4 --seed0 440300 --envs 20 --threads 2 > out/gh/g1_pre_v3_t080.log 2>&1
nice -n 19 $PY -u gh_run.py --name g1_si_r20_t055 --card si_r20 --tau 0.055 --deck hog26 --ghosts 75 --reps 4 --seed0 440300 --envs 20 --threads 2 > out/gh/g1_si_r20_t055.log 2>&1
nice -n 19 $PY gh_analyze.py --tag G1 --cfgs g1_pre_v3_t080,g1_si_r20_t055 --ref g1_pre_v3_t080 > out/gh/g1_analyze.log 2>&1
echo ALL_DONE_G1 $(date -u) >> out/gh/g1_analyze.log
