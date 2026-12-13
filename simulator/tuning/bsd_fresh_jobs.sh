#!/bin/bash
# PRE-REGISTRATION (written 2026-12-08 19:25 UTC, before any of these games were played)
# Question: does bsd_r3 (3 rounds of 10-deck self-imitation from pre_v3 + board input) beat pre_v3 in fair same-deck mirrors?
# Setting: identical to the bsd_go.sh "va" evaluation (lock 1.0, perfect opponent-play info, abilities off, seats balanced),
#   10 decks x 400 games, FRESH seeds 8000000 + 200*k (never used before).
# Primary:   mean over the 10 decks of the learner score (win + 0.5 draw) > 0.50, 95 % CI by bootstrap over games within deck.
# Secondary: (a) the same mean over the 9 decks other than Hog 2.6 > 0.50;  (b) Hog 2.6 alone < 0.50 (the first look gave 0.31).
# First look (seeds 52000+, not fresh): 10-deck mean win 0.525; Hog 0.310; 9 other decks 0.549.
# No checkpoint selection: bsd_r3 is simply the last round.
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
E=out/bsd/fresh; L=out/bsd/fresh/logs; mkdir -p $L
X="--lock 1.0 --opp_info perfect --threads 2"
J=$E/jobs.txt; : > $J
for k in 0 1 2 3 4 5 6 7 8 9; do
  for s in 0 1; do
    W=""; [ $s = 1 ] && W="--swap"
    echo "$PY -u bsd_fresh_run.py --name va_d$k.s$s --opp vs --card bsd_r3 --card1 pre_v3 --deck0 $k --deck1 $k $W --games 200 --seed0 $((8000000 + 200 * k)) --envs 100 --outdir $E $X > $L/va_d$k.s$s.log 2>&1" >> $J
  done
done
xargs -P 6 -I CMD bash -c CMD < $J
echo EVAL_RUNS_DONE $(date -u)
$PY bsd_report.py --dir $E --learner bsd_r3
echo ALL_DONE_BSDF $(date -u)
