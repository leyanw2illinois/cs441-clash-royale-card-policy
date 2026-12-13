#!/bin/bash
# timing v2, stage 2: pre-train on the public corpus, zero-shot on our own data
cd $HOME/katacr-reproduction/event_policy
PY=$HOME/katacr-reproduction/envs/evt/bin/python
L=$HOME/katacr-reproduction/logs
while ! grep -q PREPDONE $L/t_prep.log 2>/dev/null; do sleep 20; done
S="--steps 12000 --hog-share 0.15 --amp --eval-every 1000"
$PY -u train_t.py pretrain --name t_pre_surv_kin $S --kin > $L/t_pre_surv_kin.log 2>&1
$PY -u train_t.py pretrain --name t_pre_surv $S > $L/t_pre_surv.log 2>&1
$PY -u train_t.py pretrain --name t_pre_surv_kin_init $S --kin --init out/pre_v3.pt > $L/t_pre_surv_kin_init.log 2>&1
$PY -u train_t.py pretrain --name t_pre_bin_kin $S --kin --binary > $L/t_pre_bin_kin.log 2>&1
echo STAGE2DONE > $L/t_stage2.done
