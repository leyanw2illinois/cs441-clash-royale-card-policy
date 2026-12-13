#!/bin/bash
# agent E 2026-12-06: card/placement checkpoints in crforge, plain tau 0.08 / lock 4.0 / no shield (= C3 arm t080_f),
# same seeds as t080_f (trainer v3: 1000 games seed 50000; pool tune: 1000 games seed 60000).  3 processes at a time.
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
O=out/ck
COMMON="--tau 0.08 --shield none --lock 4.0 --r_troop 0.6 --games 1000 --split tune --trainer v3 --threads 2 --outdir $O"
ln -sfn ../p3/t080_f__trainer $O/def_t080_f__trainer
ln -sfn ../p3/t080_f__pool $O/def_t080_f__pool
for opp in trainer pool; do
  if [ $opp = trainer ]; then S=50000; E=128; else S=60000; E=250; fi
  for ck in pre_v3 fl_b16 fl_c; do
    $PY -u ck_run_cfg.py --card $ck --name ck_$ck --opp $opp --seed0 $S --envs $E $COMMON > $O/logs/ck_$ck.$opp.log 2>&1 &
  done
  wait
done
for opp in trainer pool; do
  echo "sanity $opp: default t080_f vs ck_pre_v3"; $PY ck_compare.py $O/def_t080_f__$opp $O/ck_pre_v3__$opp
done
$PY analyze_p3.py --tag CK --cfgs def_t080_f,ck_pre_v3,ck_fl_b16,ck_fl_c --ref ck_pre_v3 --outdir $O
echo ALL_DONE_E
