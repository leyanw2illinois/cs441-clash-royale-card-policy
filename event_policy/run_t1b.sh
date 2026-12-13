#!/bin/bash
# timing v2, stage 1b (own-data stream): horizon head, all-deck training
cd $HOME/katacr-reproduction/event_policy
PY=$HOME/katacr-reproduction/envs/evt/bin/python
L=$HOME/katacr-reproduction/logs
while [ ! -f $L/t_stage1.done ]; do sleep 20; done
S="--d 128 --layers 3 --heads 4 --drop 0.15 --lr 1e-3 --batch 256 --epochs 6"
$PY -u train_t.py cv --name t_cv_cum_kin $S --cum --kin > $L/t_cv_cum_kin.log 2>&1
$PY -u train_t.py cv --name t_cv_bin_kin_all $S --binary --kin --train-decks all > $L/t_cv_bin_kin_all.log 2>&1
echo STAGE1BDONE > $L/t_stage1b.done
