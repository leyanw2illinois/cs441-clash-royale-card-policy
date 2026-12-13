#!/bin/bash
# agent E 2026-12-06: one round of filtered self-imitation.  usage: si_round.sh ROUND CARD OUT SEED_T SEED_P
#   e.g. si_round.sh r1 pre_v3 si_r1 100000 200000
# gen: 2 trainer procs x 3200 games + 4 pool (tune) procs x 1600 games, exploring policy (temp 1, tau U(0.04, 0.12)),
# lock 4.0, no shield -> train OUT -> paired eval vs out/ck/ck_pre_v3 (tau 0.08, greedy) -> report.
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
R=$1; CARD=$2; OUT=$3; ST=$4; SP=$5
G=out/si/gen_$R
mkdir -p $G out/si/logs
C="--card $CARD --temp 1.0 --tau_lo 0.04 --tau_hi 0.12 --tau 0.08 --shield none --lock 4.0 --r_troop 0.6 --split tune --trainer v3 --threads 2 --outdir $G"
for i in 0 1; do
  $PY -u si_gen.py --name t$i --opp trainer --seed0 $((ST + i * 3200)) --games 3200 --envs 128 $C > out/si/logs/gen_$R.t$i.log 2>&1 &
done
for i in 0 1 2 3; do
  $PY -u si_gen.py --name p$i --opp pool --seed0 $((SP + i * 1600)) --games 1600 --envs 250 $C > out/si/logs/gen_$R.p$i.log 2>&1 &
done
wait
echo GEN_DONE $(date)
RUNS=$(ls -d $G/*__trainer $G/*__pool | paste -sd,)
$PY si_report.py $RUNS > out/si/report_gen_$R.txt 2>&1
cat out/si/report_gen_$R.txt
$PY -u si_train.py --runs $RUNS --init $CARD --out $OUT --steps 3000 --lr 1e-4 --ess_min 0.3 > out/si/logs/train_$OUT.log 2>&1
tail -3 out/si/logs/train_$OUT.log
echo TRAIN_DONE $(date)
E="--tau 0.08 --shield none --lock 4.0 --r_troop 0.6 --games 1000 --split tune --trainer v3 --threads 2 --outdir out/ck"
$PY -u ck_run_cfg.py --card $OUT --name ck_$OUT --opp trainer --seed0 50000 --envs 128 $E > out/ck/logs/ck_$OUT.trainer.log 2>&1 &
$PY -u ck_run_cfg.py --card $OUT --name ck_$OUT --opp pool --seed0 60000 --envs 250 $E > out/ck/logs/ck_$OUT.pool.log 2>&1 &
wait
$PY analyze_p3.py --tag SI_$OUT --cfgs ck_pre_v3,ck_$OUT --ref ck_pre_v3 --outdir out/ck
echo ALL_DONE_E2 $R $(date)
