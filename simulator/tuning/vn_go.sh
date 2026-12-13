#!/bin/bash
# vn (2026-12-10) queue: value net (stage A) -> go / no-go -> search with V leaf (stage B).  Resumable: every job skips
# when its done file exists, every stage writes out/vn/DONE_<stage>.  Resume:
#   cd ~/katacr-reproduction/sim/tuning && setsid nohup bash vn_go.sh >> out/vn/vn_go.log 2>&1 < /dev/null &
cd ~/katacr-reproduction/sim/tuning || exit 1
PY=~/katacr-reproduction/envs/evt/bin/python
O=out/vn
mkdir -p $O/logs $O/gen $O/b $O/smoke
echo "== vn_go start $(date -u +%FT%T) pid $$"
echo $$ > $O/vn_go.pid

runq() {   # $1 = jobs file: lines "NAME script args..."; 4 at a time; fails if any job lacks its done file
  xargs -P 4 -L 1 bash -c 'n=$0; nice -n 10 '"$PY"' "$@" > out/vn/logs/$n.log 2>&1; echo "job $n rc $? $(date -u +%T)"' < "$1"
}

if [ ! -f $O/DONE_SMOKE ]; then
  $PY -c "
import sys; sys.path.insert(0, '/home/leyanw2/katacr-reproduction/event_policy')
import torch
a = torch.load('/home/leyanw2/katacr-reproduction/event_policy/out/xi_r1.pt', map_location='cpu', weights_only=False)['vocab']
b = torch.load('/home/leyanw2/katacr-reproduction/event_policy/out/pre_v3.pt', map_location='cpu', weights_only=False)['vocab']
assert list(a) == list(b), 'vocab differs'; print('vocab ok', len(a))" || exit 1
  cat > $O/jobs_smoke.txt <<EOF
sf vn_gen.py --name fs --kind fl --card xi_r1 --games 4 --seed0 295000 --outdir $O/smoke
sm vn_gen.py --name ms --kind mirror --card xi_r1 --card1 pre_v3 --games 4 --seed0 295990 --outdir $O/smoke
EOF
  runq $O/jobs_smoke.txt
  ls $O/smoke/fs/vn_done.json $O/smoke/ms/vn_done.json || exit 1
  rm -f $O/ckpt/vn_smoke.pt
  nice -n 10 $PY vn_train.py --out vn_smoke --gen $O/smoke --steps 60 --summary smoke_a.txt > $O/logs/smoke_train.log 2>&1 || { tail -5 $O/logs/smoke_train.log; exit 1; }
  rm -rf $O/smoke/bf $O/smoke/bm
  cat > $O/jobs_smoke_b.txt <<EOF
sbf vn_run.py --name bf --opp fl --leaf0 mix --roll_opp fli_ge --vnet $O/ckpt/vn_smoke.pt --games 2 --seed0 296998 --H 3 --outdir $O/smoke
sbm vn_run.py --name bm --opp mirror --leaf0 v --leaf1 old --vnet $O/ckpt/vn_smoke.pt --games 2 --seed0 296998 --H 3 --outdir $O/smoke
EOF
  runq $O/jobs_smoke_b.txt
  ls $O/smoke/bf/vn_done.json $O/smoke/bm/vn_done.json || exit 1
  touch $O/DONE_SMOKE; echo "== DONE_SMOKE $(date -u +%T)"
fi

if [ ! -f $O/DONE_GEN ]; then
  : > $O/jobs_gen.txt
  for s in 295000 295050 295100 295150 295200 295250 295300 295350 295400 295450; do
    echo "fx$s vn_gen.py --name fx$s --kind fl --card xi_r1 --games 50 --seed0 $s --outdir $O/gen" >> $O/jobs_gen.txt; done
  for s in 295500 295550 295600 295650; do
    echo "fp$s vn_gen.py --name fp$s --kind fl --card pre_v3 --games 50 --seed0 $s --outdir $O/gen" >> $O/jobs_gen.txt; done
  for s in 295700 295750 295800; do
    echo "mx$s vn_gen.py --name mx$s --kind mirror --card xi_r1 --card1 xi_r1 --games 50 --seed0 $s --outdir $O/gen" >> $O/jobs_gen.txt; done
  for s in 295850 295900 295950; do
    echo "mp$s vn_gen.py --name mp$s --kind mirror --card xi_r1 --card1 pre_v3 --games 50 --seed0 $s --outdir $O/gen" >> $O/jobs_gen.txt; done
  runq $O/jobs_gen.txt
  [ "$(ls $O/gen/*/vn_done.json | wc -l)" -eq 20 ] || { echo "gen incomplete"; exit 1; }
  touch $O/DONE_GEN; echo "== DONE_GEN $(date -u +%T)"
fi

if [ ! -f $O/DONE_A ]; then
  if [ ! -f $O/vn_v1_report.json ]; then
    rm -f $O/ckpt/vn_v1.pt
    nice -n 10 $PY vn_train.py --out vn_v1 --steps 4000 > $O/logs/train_v1.log 2>&1 || { tail -5 $O/logs/train_v1.log; exit 1; }
  fi
  touch $O/DONE_A; echo "== DONE_A $(date -u +%T)"
fi

GO=$($PY -c "import json; print(json.load(open('$O/vn_v1_report.json'))['go'])")
echo "== stage A go: $GO"
if [ "$GO" != "True" ]; then
  echo "NO-GO after stage A (see $O/summary_a.txt); stage B not run" >> $O/summary_a.txt
  touch $O/NO_GO $O/ALL_DONE_VN; echo "== ALL_DONE_VN (no-go) $(date -u +%T)"; exit 0
fi

if [ ! -f $O/DONE_B ]; then
  : > $O/jobs_b.txt
  for s in 296000 296016 296032 296048; do
    echo "F0.$s vn_run.py --name F0.c$s --opp fl --leaf0 off --games 16 --seed0 $s" >> $O/jobs_b.txt; done
  for s in 296000 296016 296032 296048; do
    echo "Fold.$s vn_run.py --name Fold.c$s --opp fl --leaf0 old --roll_opp fli_ge --games 16 --seed0 $s" >> $O/jobs_b.txt
    echo "Fv.$s vn_run.py --name Fv.c$s --opp fl --leaf0 v --roll_opp fli_ge --games 16 --seed0 $s" >> $O/jobs_b.txt; done
  for s in 296100 296125; do
    echo "Mv0.$s vn_run.py --name Mv0.c$s --opp mirror --leaf0 v --leaf1 old --games 25 --seed0 $s" >> $O/jobs_b.txt
    echo "Mv1.$s vn_run.py --name Mv1.c$s --opp mirror --leaf0 old --leaf1 v --games 25 --seed0 $s" >> $O/jobs_b.txt; done
  for s in 296000 296016 296032 296048; do
    echo "Fmix.$s vn_run.py --name Fmix.c$s --opp fl --leaf0 mix --roll_opp fli_ge --games 16 --seed0 $s" >> $O/jobs_b.txt; done
  runq $O/jobs_b.txt
  nice -n 10 $PY vn_report_b.py > $O/logs/report_b.log 2>&1
  [ "$(ls $O/b/*/vn_done.json | wc -l)" -eq 20 ] || { echo "stage B incomplete"; exit 1; }
  touch $O/DONE_B; echo "== DONE_B $(date -u +%T)"
fi
touch $O/ALL_DONE_VN; echo "== ALL_DONE_VN $(date -u +%T)"
