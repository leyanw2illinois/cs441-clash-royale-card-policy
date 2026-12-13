#!/bin/bash
# final test on the battles collected after the freeze (each frozen pipeline is evaluated exactly once)
cd $HOME/katacr-reproduction/event_policy
PY=$HOME/katacr-reproduction/envs/evt/bin/python
L=$HOME/katacr-reproduction/logs
sha256sum -c <(grep -E 'out/(pre_v3|t_pre_bin_kin_init|old_card_all|t_old_all)\.pt' out/FROZEN.txt) > $L/f_sha_check.log 2>&1 || { echo "frozen checkpoints changed" >> $L/f_sha_check.log; exit 1; }
$PY -u eval_fresh.py prep > $L/f_prep.log 2>&1
$PY -u eval_fresh.py run --card out/pre_v3.pt --timing out/t_pre_bin_kin_init.pt --tau 0.1256 --name final > $L/f_run_final.log 2>&1
$PY -u eval_fresh.py run --card out/old_card_all.pt --timing out/t_old_all.pt --tau 0.1582 --name old --own-vars > $L/f_run_old.log 2>&1
$PY -u compare.py fresh_final_card fresh_old_card > $L/f_cmp_card.log 2>&1
$PY -u compare_t.py --boot 400 fresh_final_time fresh_old_time > $L/f_cmp_time.log 2>&1
$PY -u joint_eval.py cmp fresh_final_joint fresh_old_joint --boot 1000 > $L/f_cmp_joint.log 2>&1
echo DONE > $L/f_eval.done
