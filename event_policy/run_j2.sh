#!/bin/bash
cd $HOME/katacr-reproduction/event_policy
PY=$HOME/katacr-reproduction/envs/evt/bin/python
L=$HOME/katacr-reproduction/logs
while [ ! -f $L/j_cards.done ]; do sleep 15; done
$PY -u joint_eval.py eval --card g_card_pre_v3 --timing t_pre_bin_kin --name j_new_rm > $L/j_eval.log 2>&1
$PY -u joint_eval.py eval --card g_card_cv --timing t_cv_bin --name j_old_rm >> $L/j_eval.log 2>&1
$PY -u joint_eval.py eval --card g_card_pre_v3 --timing t_base_elixir_lin --name j_elixir_rm >> $L/j_eval.log 2>&1
$PY -u joint_eval.py eval --card g_card_pre_v3 --timing t_cv_bin --name j_newcard_oldtime >> $L/j_eval.log 2>&1
$PY -u joint_eval.py eval --card g_card_cv --timing t_pre_bin_kin --name j_oldcard_newtime >> $L/j_eval.log 2>&1
$PY -u joint_eval.py eval --card g_card_pre_v3 --timing t_pre_bin_kin --tau 0.278 --name j_new_tau278 >> $L/j_eval.log 2>&1
$PY -u joint_eval.py eval --card g_card_pre_v3 --timing t_pre_bin_kin --tau 0.2418 --name j_new_tau242 >> $L/j_eval.log 2>&1
$PY -u joint_eval.py cmp j_new_rm j_old_rm j_new_rm j_elixir_rm j_new_rm j_newcard_oldtime j_new_rm j_oldcard_newtime --boot 300 > $L/j_cmp.log 2>&1
echo DONE > $L/j_eval.done
