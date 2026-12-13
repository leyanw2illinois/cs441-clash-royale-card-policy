#!/bin/bash
# agent E 2026-12-07: board-state policy, first batch = reference eval + 3 rounds of filtered self-imitation.
# usage: bs_batch.sh LOCK      (no-handicap setting: opp_info perfect, crforge legal mask, lock LOCK, eval tau 0.055 greedy)
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
LOCK=$1
GD=out/bs/gen; ED=out/bs/eval; L=out/bs/logs
mkdir -p $GD $ED $L
X="--lock $LOCK --opp_info perfect --threads 2"

evalarm () {   # evalarm NAME CARD : 1000 trainer games (seeds 50000+, 2 procs) + 1000 pool games (60000+, 5 procs)
  for i in 0 1; do
    $PY -u bs_run.py --name e_$1.p$i --opp trainer --card $2 --tau 0.055 --games 500 --seed0 $((50000 + 500 * i)) --envs 128 --outdir $ED $X > $L/e_$1.t$i.log 2>&1 &
  done
  for i in 0 1 2 3 4; do
    $PY -u bs_run.py --name e_$1.p$i --opp pool --card $2 --tau 0.055 --games 200 --seed0 $((60000 + 200 * i)) --envs 200 --outdir $ED $X > $L/e_$1.p$i.log 2>&1 &
  done
  wait
}

genround () {  # genround R CARD OPPA OPPB BASE
  G=$GD/$1
  S="--card $2 --mode sample --tau_lo 0.035 --tau_hi 0.085 --temp 1.0 --outdir $G $X"
  for i in 0 1; do
    $PY -u bs_run.py --name t$i --opp trainer --games 1500 --seed0 $(($5 + 1500 * i)) --envs 128 $S > $L/g_$1.t$i.log 2>&1 &
  done
  for i in 0 1 2 3; do
    $PY -u bs_run.py --name p$i --opp pool --games 600 --seed0 $(($5 + 8000 + 600 * i)) --envs 200 $S > $L/g_$1.p$i.log 2>&1 &
  done
  $PY -u bs_run.py --name sa --opp self --card1 $3 --games 800 --seed0 $(($5 + 16000)) --envs 128 $S > $L/g_$1.sa.log 2>&1 &
  $PY -u bs_run.py --name sb --opp self --card1 $4 --games 800 --seed0 $(($5 + 23000)) --envs 128 $S > $L/g_$1.sb.log 2>&1 &
  wait
}

[ -f $ED/e_si_r20.p4__pool/meta.json ] || evalarm si_r20 si_r20
echo REF_DONE $(date)
PREV2=si_r21; PREV1=si_r22; CUR=bs_r0
for R in 1 2 3; do
  BASE=$((407000 + 30000 * (R - 1)))
  genround r$R $CUR $PREV1 $PREV2 $BASE
  echo GEN_DONE r$R $(date)
  if [ $R = 1 ]; then $PY bs_init.py --base si_r20 --out bs_r0 --check $GD/r1/t0__trainer --check_only > $L/warmstart_check.log 2>&1; tail -c 900 $L/warmstart_check.log; fi
  RUNS=$(ls -d $GD/r$R/*__* | paste -sd,)
  $PY -u bs_train.py --runs $RUNS --init $CUR --out bs_r$R --steps 3000 > $L/train_bs_r$R.log 2>&1
  tail -2 $L/train_bs_r$R.log | cut -c1-400
  echo TRAIN_DONE r$R $(date)
  evalarm bs_r$R bs_r$R
  ARMS=$(seq -s, 1 $R | sed 's/\([0-9]\)/e_bs_r\1/g')
  $PY bs_analyze.py --dir $ED --ref e_si_r20 --arms $ARMS
  echo EVAL_DONE r$R $(date)
  PREV2=$PREV1; PREV1=bs_r$R; CUR=bs_r$R
done
echo ALL_DONE_BS $(date)
