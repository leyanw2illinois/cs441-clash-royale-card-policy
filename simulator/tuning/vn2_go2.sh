#!/bin/bash
# vn2 time-boxed continuation (replaces vn2_go.sh after DONE_SMOKE): wait for the running board-feature regeneration,
# train vn2_mlp (sanity) and vn2_v2 (frozen trunk; v2f dropped for time), decide, and if GO run stage B FL arms only
# (F0 / Fold / Fv on 296000-296063).  Resumable.  Resume:
#   cd ~/katacr-reproduction/sim/tuning && setsid nohup bash vn2_go2.sh >> out/vn2/vn2_go.log 2>&1 < /dev/null &
cd ~/katacr-reproduction/sim/tuning || exit 1
PY=~/katacr-reproduction/envs/evt/bin/python
O=out/vn2
echo "== vn2_go2 start $(date -u +%FT%T) pid $$"
echo $$ > $O/vn2_go2.pid

runq() {
  xargs -P 4 -L 1 bash -c 'n=$0; nice -n 10 '"$PY"' "$@" > out/vn2/logs/$n.log 2>&1; echo "job $n rc $? $(date -u +%T)"' < "$1"
}

if [ ! -f $O/DONE_GEN ]; then
  while pgrep -u "$USER" -f "vn2_gen.py" > /dev/null; do sleep 20; done
  runq $O/jobs_gen.txt          # only jobs without vn_done.json do any work
  [ "$(ls $O/gen/*/vn_done.json | wc -l)" -eq 20 ] || { echo "gen incomplete"; exit 1; }
  touch $O/DONE_GEN; echo "== DONE_GEN $(date -u +%T)"
fi

if [ ! -f $O/DONE_A ]; then
  for m in mlp v2; do
    if [ ! -f $O/vn2_$m"_report.json" ]; then
      rm -f $O/ckpt/vn2_$m.pt
      nice -n 10 $PY vn2_train.py --out vn2_$m --model $m --batch 1024 > $O/logs/train_$m.log 2>&1 || { tail -5 $O/logs/train_$m.log; exit 1; }
      echo "== trained $m $(date -u +%T)"
    fi
  done
  rm -f $O/GO $O/NO_GO
  $PY vn2_decide.py || exit 1
  touch $O/DONE_A; echo "== DONE_A $(date -u +%T)"
fi

if [ -f $O/NO_GO ]; then
  touch $O/ALL_DONE_VN2; echo "== ALL_DONE_VN2 (no-go) $(date -u +%T)"; exit 0
fi

LEAF=$(head -1 $O/leaf.txt)
if [ ! -f $O/DONE_B ]; then
  : > $O/jobs_b2.txt
  for s in 296000 296016 296032 296048; do
    echo "Fold.$s vn2_run.py --name Fold.c$s --opp fl --leaf0 old --roll_opp fli_ge --games 16 --seed0 $s --outdir $O/b" >> $O/jobs_b2.txt
    echo "Fv.$s vn2_run.py --name Fv.c$s --opp fl --leaf0 v --roll_opp fli_ge --vnet $LEAF --games 16 --seed0 $s --outdir $O/b" >> $O/jobs_b2.txt; done
  for s in 296000 296016 296032 296048; do
    echo "F0.$s vn2_run.py --name F0.c$s --opp fl --leaf0 off --games 16 --seed0 $s --outdir $O/b" >> $O/jobs_b2.txt; done
  runq $O/jobs_b2.txt
  nice -n 10 $PY vn2_report_b.py > $O/logs/report_b.log 2>&1
  [ "$(ls $O/b/*/vn_done.json | wc -l)" -eq 12 ] || { echo "stage B incomplete"; exit 1; }
  touch $O/DONE_B; echo "== DONE_B $(date -u +%T)"
fi
touch $O/ALL_DONE_VN2; echo "== ALL_DONE_VN2 $(date -u +%T)"
