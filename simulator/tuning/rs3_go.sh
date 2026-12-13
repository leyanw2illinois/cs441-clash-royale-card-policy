#!/bin/bash
# rs3 (2026-12-10) queue: best response to a known opponent (FirstLight General's real network in the rollouts).
# 4 processes (1 CPU worker left for profiling), 8-game chunks in step 2.
# 21:1x coordinator: step 2 = F0 + R20 only (R10/Fold/R30 only if out/rs3/RUN_ABL); distillation only if out/rs3/GO_DISTILL.
# step 1 smoke + timing (294200-294219) -> step 2 paired arms vs FL General (296000-296063, order F0 R20 R10 Fold R30)
# -> report + pre-set rule -> step 3 (rs3_distill.sh) only if out/rs3/RULE_MET.  Resumable (markers out/rs3/DONE_*).
# Resume:  cd ~/katacr-reproduction/sim/tuning && setsid nohup bash rs3_go.sh >> out/rs3/rs3_go.log 2>&1 < /dev/null &
cd ~/katacr-reproduction/sim/tuning || exit 1
PY=~/katacr-reproduction/envs/evt/bin/python
O=out/rs3
mkdir -p $O/logs $O/smoke
echo "== rs3_go start $(date -u +%FT%T) pid $$"
echo $$ > $O/rs3_go.pid

NP=9   # 23:4x coordinator: up to ~12 python processes on the 12-CPU pod (single-threaded each)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
runq() {
  xargs -P $NP -L 1 bash -c 'n=$0; nice -n 10 '"$PY"' "$@" > out/rs3/logs/$n.log 2>&1; echo "job $n rc $? $(date -u +%T)"' < "$1"
}

if [ ! -f $O/DONE_S1 ]; then
  while pgrep -u "$USER" -f "rs3_run.py --name T" > /dev/null; do sleep 20; done   # restarted queue: let running smoke jobs end
  cat > $O/jobs_s1.txt <<EOF
T30 rs3_run.py --name T30 --mode fair --roll fl --H 30 --games 2 --seed0 294210 --outdir $O/smoke
T20 rs3_run.py --name T20 --mode fair --roll fl --H 20 --games 2 --seed0 294205 --outdir $O/smoke
T10 rs3_run.py --name T10 --mode fair --roll fl --H 10 --games 4 --seed0 294200 --check 30 --outdir $O/smoke
Tf rs3_run.py --name Tf --mode fair --roll fli_ge --H 10 --games 2 --seed0 294215 --outdir $O/smoke
EOF
  for n in T30 T20 T10 Tf; do [ -f $O/smoke/$n/rs3_done.json ] && sed -i "/^$n /d" $O/jobs_s1.txt; done   # resume: skip finished
  runq $O/jobs_s1.txt
  [ "$(ls $O/smoke/T*/rs3_done.json | wc -l)" -eq 4 ] || { echo "step 1 incomplete"; exit 1; }
  $PY rs3_report.py timing > $O/logs/timing.log 2>&1 || { tail -3 $O/logs/timing.log; exit 1; }
  touch $O/DONE_S1; echo "== DONE_S1 $(date -u +%T)"
fi

if [ ! -f $O/DONE_S2 ]; then
  : > $O/jobs_s2.txt
  CH="296000:8 296008:8 296016:8 296024:8 296032:8 296040:8 296048:8 296056:8"
  add() {  # arm extra-args; chunks seed0:games from $CH
    for sg in $CH; do s=$(echo $sg | cut -d: -f1); g=$(echo $sg | cut -d: -f2)
      [ -f $O/$1.c$s/rs3_done.json ] && continue   # resume: skip finished chunks
      pgrep -u "$USER" -f "rs3_run.py --name $1.c$s " > /dev/null && continue   # still running from an earlier queue
      echo "$1.$s rs3_run.py --name $1.c$s --games $g --seed0 $s $2" >> $O/jobs_s2.txt; done
  }
  add F0 "--mode off"
  # 23:2x: R20 games 296040-296063 as 5 shorter chunks on 5 processes (wave 1 = 5 x 8 games took about 2.6 h)
  CH="296000:8 296008:8 296016:8 296024:8 296032:8 296040:3 296043:3 296046:3 296049:3 296052:3 296055:3 296058:2 296060:2 296062:2"
  add R20 "--mode fair --roll fl --H 20"
  if [ -f $O/RUN_ABL ]; then
    add R10 "--mode fair --roll fl --H 10"
    add Fold "--mode fair --roll fli_ge --H 10"
    [ -f $O/DO_R30 ] && add R30 "--mode fair --roll fl --H 30"
  fi
  runq $O/jobs_s2.txt
  while pgrep -u "$USER" -f "rs3_run.py --name" > /dev/null; do sleep 30; done   # chunks of an earlier queue
  $PY rs3_report.py arms > $O/logs/arms.log 2>&1
  N=22; [ -f $O/RUN_ABL ] && N=32 && [ -f $O/DO_R30 ] && N=40
  [ "$(ls $O/*.c*/rs3_done.json | wc -l)" -eq "$N" ] || { echo "step 2 incomplete"; exit 1; }
  touch $O/DONE_S2; echo "== DONE_S2 $(date -u +%T)"
fi

if [ -f $O/RULE_MET ] && [ ! -f $O/GO_DISTILL ]; then echo "== RULE_MET ($(cat $O/RULE_MET)); distillation waits for out/rs3/GO_DISTILL"; exit 0; fi
if [ -f $O/RULE_MET ]; then
  if [ -f rs3_distill.sh ]; then
    bash rs3_distill.sh || exit 1
  else
    echo "== RULE_MET but rs3_distill.sh missing"; exit 1
  fi
fi
touch $O/ALL_DONE_RS3; echo "== ALL_DONE_RS3 $(date -u +%T)"
