#!/bin/bash
# agent E 2026-12-06: final paired test on FRESH seeds (trainer v3 seed0 500000, pool TUNE seed0 600000; never used before)
# arms {pre_v3, si_r1, si_r2} x tau {0.08, 0.055}; lock 4.0, no shield, greedy; 1000 games each; 10 processes at a time.
cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
O=out/fresh
mkdir -p $O/logs
J=$O/jobs.txt; : > $J
for opp in pool trainer; do
  if [ $opp = trainer ]; then S=500000; E=128; else S=600000; E=250; fi
  for ck in pre_v3 si_r1 si_r2; do
    for t in 080 055; do
      echo "$PY -u ck_run_cfg.py --card $ck --name f_$ck.t$t --opp $opp --seed0 $S --envs $E --tau 0.$t --shield none --lock 4.0 --r_troop 0.6 --games 1000 --split tune --trainer v3 --threads 2 --outdir $O > $O/logs/f_$ck.t$t.$opp.log 2>&1" >> $J
    done
  done
done
xargs -P 10 -I CMD bash -c CMD < $J
ls $O/*/games.jsonl | xargs -n1 wc -l
$PY analyze_p3.py --tag FRESH --cfgs f_pre_v3.t080,f_pre_v3.t055,f_si_r1.t080,f_si_r1.t055,f_si_r2.t080,f_si_r2.t055 --ref f_pre_v3.t080 --outdir $O
echo ALL_DONE_E3 $(date)
