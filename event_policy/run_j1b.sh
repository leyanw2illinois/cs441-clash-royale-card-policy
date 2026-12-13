#!/bin/bash
cd $HOME/katacr-reproduction/event_policy
PY=$HOME/katacr-reproduction/envs/evt/bin/python
L=$HOME/katacr-reproduction/logs
while [ ! -f $L/t_stage4b.done ]; do sleep 15; done
$PY -u joint_eval.py cards --ckpt out/pre_v3.pt --name g_card_pre_v3 > $L/j_cards_pre_v3.log 2>&1
$PY -u joint_eval.py tau out/t_pre_bin_kin.pt > $L/j_tau_bin_kin.log 2>&1
while pgrep -f 'joint_eval.py cards --cv' > /dev/null; do sleep 15; done
if [ ! -f out/g_card_cv.npz ]; then $PY -u joint_eval.py cards --cv --name g_card_cv > $L/j_cards_cv.log 2>&1; fi
echo DONE > $L/j_cards.done
