#!/bin/bash
cd $HOME/katacr-reproduction/event_policy
PY=$HOME/katacr-reproduction/envs/evt/bin/python
L=$HOME/katacr-reproduction/logs
$PY -u probe_timing.py calib t_pre_bin_kin t_pre_surv_kin t_cv_bin_kin t_cv_bin > $L/t_calib.log 2>&1
$PY -u probe_timing.py probe out/t_pre_bin_kin.pt > $L/t_probe_bin_kin.log 2>&1
$PY -u probe_timing.py probe out/t_pre_surv_kin.pt > $L/t_probe_surv_kin.log 2>&1
$PY -u compare_t.py --boot 200 t_base_feat_kin_lin t_base_feat_lin t_base_feat_kin_mlp t_base_feat_mlp t_cv_bin t_base_feat_mlp t_cv_bin_kin t_cv_bin t_cv_surv t_cv_bin t_cv_bin_kin_all t_cv_bin_kin t_pre_bin_kin t_cv_bin_kin t_pre_bin_kin t_cv_bin t_pre_bin_kin t_pre_surv_kin > $L/t_compare.log 2>&1
echo DONE > $L/t_analysis.done
