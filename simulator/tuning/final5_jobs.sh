#!/bin/bash
# coordinator 2026-12-07 14:30 UTC: fifth fresh-seed test after rounds 19-22. No further rounds are chained.
# PRE-REGISTERED before any of these games ran:
#   candidate = si_r20 at tau 0.055 (rule: best trainer+pool crown-diff sum on the OLD seeds among r19..r22:
#               r19 1.174+0.338, r20 1.307+0.340, r21 1.176+0.340, r22 1.277+0.342)
#   reference = pre_v3 at tau 0.08; primary = paired crown difference per opponent, 95% bootstrap interval
#   also planned: si_r20@0.055 minus si_r14@0.055 (si_r14 is the current validated pick; does going on to r20 help?)
#   exploratory only (not part of the claim): si_r22@0.055 (latest round)
#   opponents = trainer v3 (seed0 5000000), pool TUNE split (seed0 5100000); seeds never used before.
#   The held-out deck split is NOT used here (it was used once in out/final).
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
O=out/final5
mkdir -p $O/logs
J=$O/jobs.txt; : > $J
for opp in pool trainer; do
  if [ $opp = trainer ]; then S=5000000; E=128; else S=5100000; E=250; fi
  for a in pre_v3:080 si_r14:055 si_r20:055 si_r22:055; do
    ck=${a%%:*}; t=${a##*:}
    echo "$PY -u ck_run_cfg.py --card $ck --name y_$ck.t$t --opp $opp --seed0 $S --envs $E --tau 0.$t --shield none --lock 4.0 --r_troop 0.6 --games 1000 --split tune --trainer v3 --threads 2 --outdir $O > $O/logs/y_$ck.t$t.$opp.log 2>&1" >> $J
  done
done
xargs -P 8 -I CMD bash -c CMD < $J
C=y_pre_v3.t080,y_si_r14.t055,y_si_r20.t055,y_si_r22.t055
$PY analyze_p3.py --tag FINAL5 --cfgs $C --ref y_pre_v3.t080,y_si_r14.t055 --outdir $O
echo ALL_DONE_FINAL5 $(date -u)
