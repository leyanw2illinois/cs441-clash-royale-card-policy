#!/bin/bash
# rs3b (2026-12-11) closing measurement, no training.  Resumable (markers out/rs3b/DONE_*; finished chunks skipped).
#  A: fair-information search arms on the R20 dev seeds 296000-296063 (pair with out/rs3 F0 / R20):
#     S20 = rollout opponent xi_r1 itself, I20 = rollout opponent fli_ge; K6, H20, fair fork, as R20 otherwise.
#  B: only if out/rs3b/CONF_ARM (written by rs3b_report.py arms when an arm's paired dG vs F0 has its 95 % CI above 0):
#     fresh seeds 8102200-8102399 once: 200 plain xi_r1 (P) + 200 with that search (C), paired on seeds.
# Resume:  cd ~/katacr-reproduction/sim/tuning && setsid nohup bash rs3b_go.sh >> out/rs3b/rs3b_go.log 2>&1 < /dev/null &
cd ~/katacr-reproduction/sim/tuning || exit 1
PY=~/katacr-reproduction/envs/evt/bin/python
O=out/rs3b
mkdir -p $O/logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "== rs3b_go start $(date -u +%FT%T) pid $$"

runq() {
  xargs -P 12 -L 1 bash -c 'n=$0; nice -n 10 '"$PY"' "$@" > out/rs3b/logs/$n.log 2>&1; echo "job $n rc $? $(date -u +%T)"' < "$1"
}

if [ ! -f $O/DONE_ARMS ]; then
  : > $O/jobs_arms.txt
  for ar in S20:self I20:fli_ge; do
    a=$(echo $ar | cut -d: -f1); r=$(echo $ar | cut -d: -f2)
    for i in 0 1 2 3 4 5 6 7; do
      s=$((296000 + 8 * i))
      [ -f $O/$a.c$s/rs3_done.json ] && continue
      echo "$a.$s rs3b_run.py --name $a.c$s --mode fair --roll $r --H 20 --games 8 --seed0 $s" >> $O/jobs_arms.txt
    done
  done
  runq $O/jobs_arms.txt
  $PY rs3b_report.py arms > $O/logs/arms.log 2>&1
  [ "$(ls $O/S20.c*/rs3_done.json $O/I20.c*/rs3_done.json 2>/dev/null | wc -l)" -eq 16 ] || { echo "arms incomplete"; exit 1; }
  touch $O/DONE_ARMS; echo "== DONE_ARMS $(date -u +%T)"; cat $O/summary_arms.txt
fi

if [ -f $O/CONF_ARM ] && [ ! -f $O/DONE_CONF ]; then
  ARM=$(head -1 $O/CONF_ARM); R=self; [ "$ARM" = I20 ] && R=fli_ge
  : > $O/jobs_conf.txt
  for i in $(seq 0 9); do
    s=$((8102200 + 20 * i))
    [ -f $O/P.c$s/rs3_done.json ] || echo "P.$s rs3b_run.py --name P.c$s --mode off --games 20 --seed0 $s" >> $O/jobs_conf.txt
  done
  for i in $(seq 0 19); do
    s=$((8102200 + 10 * i))
    [ -f $O/C.c$s/rs3_done.json ] || echo "C.$s rs3b_run.py --name C.c$s --mode fair --roll $R --H 20 --games 10 --seed0 $s" >> $O/jobs_conf.txt
  done
  runq $O/jobs_conf.txt
  [ "$(ls $O/P.c*/rs3_done.json 2>/dev/null | wc -l)" -eq 10 ] && [ "$(ls $O/C.c*/rs3_done.json 2>/dev/null | wc -l)" -eq 20 ] \
    || { echo "confirmation incomplete"; exit 1; }
  $PY rs3b_report.py conf > $O/logs/conf.log 2>&1
  touch $O/DONE_CONF; echo "== DONE_CONF $(date -u +%T)"; cat $O/summary_conf.txt
fi
touch $O/ALL_DONE_RS3B; echo "== ALL_DONE_RS3B $(date -u +%T)"
