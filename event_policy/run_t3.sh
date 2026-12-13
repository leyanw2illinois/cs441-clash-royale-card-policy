#!/bin/bash
# timing v2, stage 3 (public-corpus stream): head variants at scale
cd $HOME/katacr-reproduction/event_policy
PY=$HOME/katacr-reproduction/envs/evt/bin/python
L=$HOME/katacr-reproduction/logs
while [ ! -f out/t_pre_surv_kin.json ]; do sleep 20; done
S="--steps 12000 --hog-share 0.15 --amp --eval-every 1000"
$PY -u train_t.py pretrain --name t_pre_bin_kin $S --kin --binary > $L/t_pre_bin_kin.log 2>&1
$PY -u train_t.py pretrain --name t_pre_cum_kin $S --kin --cum > $L/t_pre_cum_kin.log 2>&1
$PY -u train_t.py pretrain --name t_pre_bin $S --binary > $L/t_pre_bin.log 2>&1
echo STAGE3DONE > $L/t_stage3.done
