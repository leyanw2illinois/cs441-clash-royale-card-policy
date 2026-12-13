#!/bin/bash
# rs3 (2026-12-11): Hog stats for the gate table (rs3_r1 and xi_r1, plain, vs FL General, seeds 236000-236191).
cd ~/katacr-reproduction/sim/tuning || exit 1
PY=~/katacr-reproduction/envs/evt/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p out/rs3/hogeval/logs
: > out/rs3/hogeval/jobs.txt
for c in xi_r1 rs3_r1; do for i in $(seq 0 11); do s=$((236000 + 16 * i))
  echo "$c.c$s rs3_hogeval.py --card $c --name $c.c$s --seed0 $s --games 16" >> out/rs3/hogeval/jobs.txt; done; done
xargs -P 6 -L 1 bash -c 'n=$0; nice -n 10 '"$PY"' "$@" > out/rs3/hogeval/logs/$n.log 2>&1; echo "job $n rc $? $(date -u +%T)"' < out/rs3/hogeval/jobs.txt
$PY rs3_hogeval.py --report
touch out/rs3/hogeval/DONE
