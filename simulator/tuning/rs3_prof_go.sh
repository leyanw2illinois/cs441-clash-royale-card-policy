#!/bin/bash
# rs3 (2026-12-10): measurement jobs (clone / FL-step profile, gating calibration) in ONE extra worker, started only once
# at most 11 rs3_run.py processes run (R20 wave 2), so the 5-worker cap holds and R20 keeps its CPUs.  Logs out/rs3/prof/.
cd ~/katacr-reproduction/sim/tuning || exit 1
PY=~/katacr-reproduction/envs/evt/bin/python
mkdir -p out/rs3/prof
while [ "$(pgrep -u "$USER" -fc 'bin/python rs3_run.py')" -gt 11 ]; do sleep 60; done
echo "prof start $(date -u +%T)"
[ -f out/rs3/prof/prof.txt ] || nice -n 19 $PY rs3_prof.py --t0 1800 --neq 40 > out/rs3/prof/prof.log 2>&1
echo "prof rc $? $(date -u +%T)"
[ -f out/rs3/prof/cal.txt ] || nice -n 19 $PY rs3_cal.py --games 8 --seed0 294200 > out/rs3/prof/cal.log 2>&1
echo "cal rc $? $(date -u +%T)"
touch out/rs3/prof/DONE_PROF
