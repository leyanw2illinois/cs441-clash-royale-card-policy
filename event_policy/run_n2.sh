#!/bin/bash
# step 4, part 2: the 8 recorded games with the REAL detector output, frozen vs robust models
cd $HOME/katacr-reproduction/event_policy
PY=$HOME/katacr-reproduction/envs/evt/bin/python
L=$HOME/katacr-reproduction/logs
while [ ! -f $L/n_stage.done ]; do sleep 20; done
$PY -u user8.py eval --card out/pre_v3.pt --timing out/t_pre_bin_kin_init.pt --name frozen > $L/n_user8_frozen.log 2>&1
$PY -u user8.py eval --card out/pre_v3n.pt --timing out/t_pre_n.pt --name robust > $L/n_user8_robust.log 2>&1
$PY -u user8.py eval --card out/pre_v3n.pt --timing out/t_pre_bin_kin_init.pt --name robustcard_frozentime > $L/n_user8_mix.log 2>&1
echo DONE > $L/n_user8.done
