#!/bin/bash
cd $HOME/katacr-reproduction/event_policy
PY=$HOME/katacr-reproduction/envs/evt/bin/python
L=$HOME/katacr-reproduction/logs
while [ ! -f $L/f_freeze.done ]; do sleep 15; done
$PY -u probe_timing.py calib t_pre_bin_kin_init t_pre_bin_kin t_cv_bin > $L/t_calib_final.log 2>&1
$PY -u probe_timing.py probe out/t_pre_bin_kin_init.pt > $L/t_probe_final.log 2>&1
echo DONE > $L/t_analysis3.done
