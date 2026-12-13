#!/bin/bash
cd $HOME/katacr-reproduction/event_policy
PY=$HOME/katacr-reproduction/envs/evt/bin/python
L=$HOME/katacr-reproduction/logs
rm -f $L/j_eval.done
$PY -u joint_eval.py tau out/t_pre_bin_kin.pt > $L/j_tau_bin_kin.log 2>&1
TAU=$($PY -c "import json; print(json.load(open('out/tau_t_pre_bin_kin.json'))['tau'])")
$PY -u joint_eval.py eval --card g_card_pre_v3 --timing t_pre_bin_kin --name j_new_rm > $L/j_eval.log 2>&1
$PY -u joint_eval.py eval --card g_card_cv --timing t_cv_bin --name j_old_rm >> $L/j_eval.log 2>&1
$PY -u joint_eval.py eval --card g_card_pre_v3 --timing t_base_elixir_lin --name j_elixir_rm >> $L/j_eval.log 2>&1
$PY -u joint_eval.py eval --card g_card_pre_v3 --timing t_cv_bin --name j_newcard_oldtime >> $L/j_eval.log 2>&1
$PY -u joint_eval.py eval --card g_card_cv --timing t_pre_bin_kin --name j_oldcard_newtime >> $L/j_eval.log 2>&1
$PY -u joint_eval.py eval --card g_card_pre_v3 --timing t_pre_bin_kin --tau $TAU --name j_new_frozen >> $L/j_eval.log 2>&1
$PY -u joint_eval.py cmp j_new_rm j_old_rm j_new_rm j_elixir_rm j_new_rm j_newcard_oldtime j_new_rm j_oldcard_newtime --boot 300 > $L/j_cmp.log 2>&1
echo DONE > $L/j_eval.done
