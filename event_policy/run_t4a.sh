#!/bin/bash
cd $HOME/katacr-reproduction/event_policy
PY=$HOME/katacr-reproduction/envs/evt/bin/python
L=$HOME/katacr-reproduction/logs
S="--steps 12000 --hog-share 0.15 --amp --eval-every 1000"
$PY -u train_t.py pretrain --name t_pre_bin $S --binary > $L/t_pre_bin.log 2>&1
$PY -u train_t.py pretrain --name t_pre_bin_kin_init $S --kin --binary --init out/pre_v3.pt > $L/t_pre_bin_kin_init.log 2>&1
echo DONE > $L/t_stage4a.done
