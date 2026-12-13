#!/bin/bash
cd $HOME/katacr-reproduction/event_policy
PY=$HOME/katacr-reproduction/envs/evt/bin/python
L=$HOME/katacr-reproduction/logs
while [ ! -f out/t_pre_bin.json ] || [ ! -f out/t_pre_cum_kin.json ]; do sleep 15; done
$PY -u compare_t.py --boot 200 t_pre_bin_kin t_pre_bin t_pre_bin_kin t_pre_cum_kin > $L/t_compare2.log 2>&1
while [ ! -f out/t_pre_bin_kin_init.json ] || [ ! -f out/t_ft_bin_kin.json ]; do sleep 15; done
$PY -u compare_t.py --boot 200 t_pre_bin_kin_init t_pre_bin_kin t_ft_bin_kin t_pre_bin_kin > $L/t_compare3.log 2>&1
echo DONE > $L/t_analysis2.done
