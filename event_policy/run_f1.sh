#!/bin/bash
# freeze: train the old pipeline on all own data (baseline for the final test) and record checksums of everything
cd $HOME/katacr-reproduction/event_policy
PY=$HOME/katacr-reproduction/envs/evt/bin/python
L=$HOME/katacr-reproduction/logs
while [ ! -f $L/j_eval2.done ]; do sleep 15; done
$PY -u eval_fresh.py fit-old-card > $L/f_old_card.log 2>&1
$PY -u train_t.py fit --name t_old_all --d 128 --layers 3 --heads 4 --drop 0.15 --lr 1e-3 --batch 256 --epochs 6 --binary > $L/f_old_time.log 2>&1
( date -u +"frozen_at_utc %Y-%m-%dT%H:%M:%SZ"; sha256sum out/pre_v3.pt out/t_pre_bin_kin_init.pt out/old_card_all.pt out/t_old_all.pt joint_eval.py eval_fresh.py train_t.py model.py kin.py tdata.py data.py; cat out/tau_t_pre_bin_kin_init.json ) > out/FROZEN.txt
echo DONE > $L/f_freeze.done
