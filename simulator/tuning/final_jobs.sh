#!/bin/bash
# coordinator 2026-12-06 18:40 UTC: FINAL paired test of the self-imitation policy.
# PRE-REGISTERED before any of these games ran:
#   candidate = si_r6 at tau 0.055 (chosen by rule: best trainer+pool crown-diff sum on the OLD seeds among r4/r5/r6:
#               r4 0.395+0.094, r5 0.364+0.124, r6 0.506+0.136)
#   reference = pre_v3 at tau 0.08
#   primary metric = paired crown difference candidate - reference, per opponent, 95% bootstrap interval
#   opponents = trainer v3 (seed0 700000), pool TUNE split (seed0 800000), pool HELD-OUT split (seed0 900000; first and only use)
#   secondary = win rate vs trainer.  Other arms (pre_v3@0.055, si_r2@0.055, si_r6@0.08) are descriptive controls.
# lock 4.0, no shield, greedy decode, 1000 games per arm per opponent, 10 processes.
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
O=out/final
mkdir -p $O/logs
J=$O/jobs.txt; : > $J
for opp in pool heldout trainer; do
  X=""; OP=pool
  if [ $opp = trainer ]; then S=700000; E=128; OP=trainer; elif [ $opp = pool ]; then S=800000; E=250; else S=900000; E=250; X="--split heldout"; fi
  for a in pre_v3:080 pre_v3:055 si_r2:055 si_r6:055 si_r6:080; do
    ck=${a%%:*}; t=${a##*:}
    [ $opp = heldout ] || X="--split tune"
    echo "$PY -u ck_run_cfg.py --card $ck --name z_$ck.t$t --opp $OP --seed0 $S --envs $E --tau 0.$t --shield none --lock 4.0 --r_troop 0.6 --games 1000 $X --trainer v3 --threads 2 --outdir $O > $O/logs/z_$ck.t$t.$opp.log 2>&1" >> $J
  done
done
xargs -P 10 -I CMD bash -c CMD < $J
ls $O/*/games.jsonl | xargs -n1 wc -l
C=z_pre_v3.t080,z_pre_v3.t055,z_si_r2.t055,z_si_r6.t055,z_si_r6.t080
$PY analyze_p3.py --tag FINAL --cfgs $C --ref z_pre_v3.t080 --outdir $O
$PY analyze_p3.py --tag FINAL_HELDOUT --cfgs $C --ref z_pre_v3.t080 --outdir $O --heldout
echo ALL_DONE_FINAL $(date -u)
