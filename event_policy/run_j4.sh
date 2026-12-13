#!/bin/bash
# combined policy evaluation (CPU except for the threshold search on the public hold-out)
cd $HOME/katacr-reproduction/event_policy
PY=$HOME/katacr-reproduction/envs/evt/bin/python
L=$HOME/katacr-reproduction/logs
rm -f $L/j_eval.done out/j_*.json out/j_*.npz
$PY -u joint_eval.py tau out/t_pre_bin_kin.pt > $L/j_tau_bin_kin.log 2>&1
TAU=$($PY -c "import json; print(json.load(open('out/tau_t_pre_bin_kin.json'))['tau'])")
$PY -u joint_eval.py eval --card g_card_pre_v3 --timing t_pre_bin_kin --tau $TAU --name j_new > $L/j_eval.log 2>&1
$PY -u joint_eval.py eval --card g_card_pre_v3 --timing t_pre_bin_kin --name j_new_or >> $L/j_eval.log 2>&1
$PY -u joint_eval.py eval --card g_card_cv --timing t_cv_bin --name j_old_or >> $L/j_eval.log 2>&1
$PY -u joint_eval.py eval --card g_card_pre_v3 --timing t_base_elixir_lin --name j_elixir_or >> $L/j_eval.log 2>&1
$PY -u joint_eval.py eval --card g_card_pre_v3 --timing t_cv_bin --name j_newcard_oldtime >> $L/j_eval.log 2>&1
$PY -u joint_eval.py eval --card g_card_cv --timing t_pre_bin_kin --name j_oldcard_newtime >> $L/j_eval.log 2>&1
$PY -u joint_eval.py cmp j_new j_old_or j_new_or j_old_or j_new_or j_elixir_or j_new_or j_newcard_oldtime j_new_or j_oldcard_newtime --boot 300 > $L/j_cmp.log 2>&1
echo DONE > $L/j_eval.done
while [ ! -f out/t_pre_bin_kin_init.json ]; do sleep 15; done
$PY -u joint_eval.py tau out/t_pre_bin_kin_init.pt > $L/j_tau_init.log 2>&1
TAU2=$($PY -c "import json; print(json.load(open('out/tau_t_pre_bin_kin_init.json'))['tau'])")
$PY -u joint_eval.py eval --card g_card_pre_v3 --timing t_pre_bin_kin_init --tau $TAU2 --name j_final > $L/j_eval2.log 2>&1
$PY -u joint_eval.py eval --card g_card_pre_v3 --timing t_pre_bin_kin_init --name j_final_or >> $L/j_eval2.log 2>&1
$PY -u joint_eval.py cmp j_final j_old_or j_final j_new j_final_or j_old_or j_final_or j_elixir_or --boot 300 > $L/j_cmp2.log 2>&1
$PY -u compare_t.py --boot 200 t_pre_bin_kin_init t_pre_bin_kin t_ft_bin_kin t_pre_bin_kin t_pre_bin_kin_init t_cv_bin > $L/t_compare3.log 2>&1
echo DONE > $L/j_eval2.done
