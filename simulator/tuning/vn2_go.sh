#!/bin/bash
# vn2 (2026-12-10) queue: diagnose vn_v1 -> regenerate traced games with board features (same seeds 295000-295999)
# -> sanity MLP, vn2_v2 (frozen trunk), vn2_v2f (fine-tuned) -> pick leaf by validation split -> go / no-go -> stage B.
# Resumable (jobs skip when done, stage markers out/vn2/DONE_*).  Resume:
#   cd ~/katacr-reproduction/sim/tuning && setsid nohup bash vn2_go.sh >> out/vn2/vn2_go.log 2>&1 < /dev/null &
cd ~/katacr-reproduction/sim/tuning || exit 1
PY=~/katacr-reproduction/envs/evt/bin/python
O=out/vn2
mkdir -p $O/logs $O/gen $O/b $O/smoke $O/ckpt
echo "== vn2_go start $(date -u +%FT%T) pid $$"
echo $$ > $O/vn2_go.pid

runq() {
  xargs -P 4 -L 1 bash -c 'n=$0; nice -n 10 '"$PY"' "$@" > out/vn2/logs/$n.log 2>&1; echo "job $n rc $? $(date -u +%T)"' < "$1"
}

if [ ! -f $O/DONE_DIAG ]; then
  nice -n 10 $PY vn2_diag.py > $O/logs/diag.log 2>&1 || { tail -5 $O/logs/diag.log; exit 1; }
  touch $O/DONE_DIAG; echo "== DONE_DIAG $(date -u +%T)"
fi

if [ ! -f $O/DONE_SMOKE ]; then
  cat > $O/jobs_smoke.txt <<EOF
sf vn2_gen.py --name fs --kind fl --card xi_r1 --games 4 --seed0 295000 --outdir $O/smoke
sm vn2_gen.py --name ms --kind mirror --card xi_r1 --card1 pre_v3 --games 4 --seed0 295990 --outdir $O/smoke
EOF
  runq $O/jobs_smoke.txt
  ls $O/smoke/fs/vn_done.json $O/smoke/ms/vn_done.json || exit 1
  for m in mlp v2; do
    rm -f $O/ckpt/vn2_smk_$m.pt
    nice -n 10 $PY vn2_train.py --out vn2_smk_$m --model $m --gen $O/smoke --max_steps 500 --summary smoke_a2.txt > $O/logs/smoke_train_$m.log 2>&1 || { tail -5 $O/logs/smoke_train_$m.log; exit 1; }
  done
  rm -rf $O/smoke/bf $O/smoke/bm
  cat > $O/jobs_smoke_b.txt <<EOF
sbf vn2_run.py --name bf --opp fl --leaf0 v --roll_opp fli_ge --vnet $O/ckpt/vn2_smk_mlp.pt --games 2 --seed0 296998 --H 3 --outdir $O/smoke
sbm vn2_run.py --name bm --opp mirror --leaf0 mix --leaf1 old --vnet $O/ckpt/vn2_smk_v2.pt --games 2 --seed0 296998 --H 3 --outdir $O/smoke
EOF
  runq $O/jobs_smoke_b.txt
  ls $O/smoke/bf/vn_done.json $O/smoke/bm/vn_done.json || exit 1
  touch $O/DONE_SMOKE; echo "== DONE_SMOKE $(date -u +%T)"
fi

if [ ! -f $O/DONE_GEN ]; then
  : > $O/jobs_gen.txt
  for s in 295000 295050 295100 295150 295200 295250 295300 295350 295400 295450; do
    echo "fx$s vn2_gen.py --name fx$s --kind fl --card xi_r1 --games 50 --seed0 $s --outdir $O/gen" >> $O/jobs_gen.txt; done
  for s in 295500 295550 295600 295650; do
    echo "fp$s vn2_gen.py --name fp$s --kind fl --card pre_v3 --games 50 --seed0 $s --outdir $O/gen" >> $O/jobs_gen.txt; done
  for s in 295700 295750 295800; do
    echo "mx$s vn2_gen.py --name mx$s --kind mirror --card xi_r1 --card1 xi_r1 --games 50 --seed0 $s --outdir $O/gen" >> $O/jobs_gen.txt; done
  for s in 295850 295900 295950; do
    echo "mp$s vn2_gen.py --name mp$s --kind mirror --card xi_r1 --card1 pre_v3 --games 50 --seed0 $s --outdir $O/gen" >> $O/jobs_gen.txt; done
  runq $O/jobs_gen.txt
  [ "$(ls $O/gen/*/vn_done.json | wc -l)" -eq 20 ] || { echo "gen incomplete"; exit 1; }
  touch $O/DONE_GEN; echo "== DONE_GEN $(date -u +%T)"
fi

# optional extra mirror games (created only if out/vn2/WANT_GENX exists): seeds 295000-295699 with mirror decks
if [ -f $O/WANT_GENX ] && [ ! -f $O/DONE_GENX ]; then
  mkdir -p $O/genx
  : > $O/jobs_genx.txt
  for s in 295000 295100 295200 295300 295400 295500 295600; do
    echo "xmx$s vn2_gen.py --name mx$s --kind mirror --card xi_r1 --card1 xi_r1 --games 50 --seed0 $s --outdir $O/genx" >> $O/jobs_genx.txt
    s2=$((s + 50))
    echo "xmp$s2 vn2_gen.py --name mp$s2 --kind mirror --card xi_r1 --card1 pre_v3 --games 50 --seed0 $s2 --outdir $O/genx" >> $O/jobs_genx.txt; done
  runq $O/jobs_genx.txt
  [ "$(ls $O/genx/*/vn_done.json | wc -l)" -eq 14 ] || { echo "genx incomplete"; exit 1; }
  touch $O/DONE_GENX; echo "== DONE_GENX $(date -u +%T)"
fi

if [ ! -f $O/DONE_A ]; then
  for m in mlp v2 v2f; do
    if [ ! -f $O/vn2_$m"_report.json" ]; then
      rm -f $O/ckpt/vn2_$m.pt
      B=1024; [ $m = v2f ] && B=512
      nice -n 10 $PY vn2_train.py --out vn2_$m --model $m --batch $B > $O/logs/train_$m.log 2>&1 || { tail -5 $O/logs/train_$m.log; exit 1; }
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
  : > $O/jobs_b.txt
  for s in 296000 296016 296032 296048; do
    echo "F0.$s vn2_run.py --name F0.c$s --opp fl --leaf0 off --games 16 --seed0 $s --outdir $O/b" >> $O/jobs_b.txt; done
  for s in 296000 296016 296032 296048; do
    echo "Fold.$s vn2_run.py --name Fold.c$s --opp fl --leaf0 old --roll_opp fli_ge --games 16 --seed0 $s --outdir $O/b" >> $O/jobs_b.txt
    echo "Fv.$s vn2_run.py --name Fv.c$s --opp fl --leaf0 v --roll_opp fli_ge --vnet $LEAF --games 16 --seed0 $s --outdir $O/b" >> $O/jobs_b.txt; done
  for s in 296100 296125; do
    echo "Mv0.$s vn2_run.py --name Mv0.c$s --opp mirror --leaf0 v --leaf1 old --vnet $LEAF --games 25 --seed0 $s --outdir $O/b" >> $O/jobs_b.txt
    echo "Mv1.$s vn2_run.py --name Mv1.c$s --opp mirror --leaf0 old --leaf1 v --vnet $LEAF --games 25 --seed0 $s --outdir $O/b" >> $O/jobs_b.txt; done
  for s in 296000 296016 296032 296048; do
    echo "Fmix.$s vn2_run.py --name Fmix.c$s --opp fl --leaf0 mix --roll_opp fli_ge --vnet $LEAF --games 16 --seed0 $s --outdir $O/b" >> $O/jobs_b.txt; done
  runq $O/jobs_b.txt
  nice -n 10 $PY vn2_report_b.py > $O/logs/report_b.log 2>&1
  [ "$(ls $O/b/*/vn_done.json | wc -l)" -eq 20 ] || { echo "stage B incomplete"; exit 1; }
  touch $O/DONE_B; echo "== DONE_B $(date -u +%T)"
fi
touch $O/ALL_DONE_VN2; echo "== ALL_DONE_VN2 $(date -u +%T)"
