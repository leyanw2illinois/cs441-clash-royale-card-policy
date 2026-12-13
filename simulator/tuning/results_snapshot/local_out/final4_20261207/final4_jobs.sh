#!/bin/bash
# coordinator 2026-12-07 10:40 UTC: fourth fresh-seed test after rounds 15-18, then rounds 19-22.
# PRE-REGISTERED before any of these games ran:
#   candidate = si_r18 at tau 0.055 (rule: best trainer+pool crown-diff sum on the OLD seeds among r15..r18:
#               r15 0.989+0.331, r16 1.024+0.355, r17 1.079+0.357, r18 1.171+0.305)
#   reference = pre_v3 at tau 0.08; primary = paired crown difference per opponent, 95% bootstrap interval
#   also planned: si_r18@0.055 minus si_r14@0.055 (does continuing past round 14 help?)
#   exploratory only (not part of the claim): si_r17@0.055 (r18 pool number dipped on old seeds), si_r18@0.04 (lower tau)
#   opponents = trainer v3 (seed0 4000000), pool TUNE split (seed0 4100000); seeds never used before.
#   The held-out deck split is NOT used here (it was used once in out/final).
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
O=out/final4
mkdir -p $O/logs
J=$O/jobs.txt; : > $J
for opp in pool trainer; do
  if [ $opp = trainer ]; then S=4000000; E=128; else S=4100000; E=250; fi
  for a in pre_v3:080 si_r14:055 si_r18:055 si_r17:055 si_r18:040; do
    ck=${a%%:*}; t=${a##*:}
    echo "$PY -u ck_run_cfg.py --card $ck --name y_$ck.t$t --opp $opp --seed0 $S --envs $E --tau 0.$t --shield none --lock 4.0 --r_troop 0.6 --games 1000 --split tune --trainer v3 --threads 2 --outdir $O > $O/logs/y_$ck.t$t.$opp.log 2>&1" >> $J
  done
done
xargs -P 8 -I CMD bash -c CMD < $J
C=y_pre_v3.t080,y_si_r14.t055,y_si_r18.t055,y_si_r17.t055,y_si_r18.t040
$PY analyze_p3.py --tag FINAL4 --cfgs $C --ref y_pre_v3.t080,y_si_r14.t055 --outdir $O
echo ALL_DONE_FINAL4 $(date -u)
bash si_round.sh r19 si_r18 si_r19 1580000 1780000 > out/si/si_round_r19.log 2>&1
bash si_round.sh r20 si_r19 si_r20 1600000 1800000 > out/si/si_round_r20.log 2>&1
bash si_round.sh r21 si_r20 si_r21 1620000 1820000 > out/si/si_round_r21.log 2>&1
bash si_round.sh r22 si_r21 si_r22 1640000 1840000 > out/si/si_round_r22.log 2>&1
echo CHAIN_R19_22_DONE $(date -u) > out/si/chain_r19_22.done
