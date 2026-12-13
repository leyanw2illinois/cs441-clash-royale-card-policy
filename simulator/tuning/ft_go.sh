#!/bin/bash
# ft (2026-12-10): pre-registered formal test of xi_r1 (coordinator 2026-12-09), one resumable queue, at most 6 processes.
#   (1) PRIMARY 10-deck mirror xi_r1 vs pre_v3 = bsd2_gate.py --reference (the xi / fli gate's mirror): deck k on seeds
#       8100000 + 200 k .. +99, each seed played twice (xi_r1 seat 0, then seat 1 = --swap) -> 200 games per deck, 2000 games.
#   (2) FL General paired: flt_gate.py's FL jobs (flt_run.py --mode greedy --deck0 0, v1 adapter) for xi_r1 AND pre_v3 on
#       seeds 8102000-8102199 (4 chunks of 50 each).
#   (3) exhibitions (ft_exh.sh / ft_exhibition.py) vs FL General v1, specialist 2 v1, Everlight; seeds 7000000-7000059,
#       6 chunks of 10 per opponent; xi_r1 at tau 0.08 = the threshold of the pre_v3 exhibition rows.
#   (4) ghost table: gh_run.py as gh_g1_jobs.sh (hog26, 75 ghosts x 4 reps, seed0 440300, envs 20, threads 2), xi_r1 at
#       tau 0.08 = the pre_v3 row's threshold; gh_analyze.py against g1_pre_v3_t080.
# Seeds >= 500000 go through ft_exec.py (drops the "reserved" assertion only).  Resume: run the same command; every part
# has a done marker.  Last line ALL_DONE_FT; table in out/ft/summary.txt.
#   cd ~/katacr-reproduction/sim/tuning; setsid nohup bash ft_go.sh >> out/ft/ft_go.log 2>&1 < /dev/null &
cd ~/katacr-reproduction/sim/tuning || exit 1
O=out/ft; L=$O/logs; mkdir -p $L $O/fl $O/exh
PY=$HOME/katacr-reproduction/envs/evt/bin/python
PAR=6
echo FT_START $(date -u)
# (1)
if [ ! -f $O/mirror/gate.json ]; then
  $PY -u ft_exec.py bsd2_gate.py --cand xi_r1 --dir $O/mirror --decks 0,1,2,3,4,5,6,7,8,9 --games 100 --seed_base 8100000 \
    --seed_step 200 --par $PAR --reference >> $L/mirror.log 2>&1 || echo "FT_WARN mirror rc $?"
fi
grep "^GATE" $L/mirror.log | tail -n 2 | cut -c1-300
echo FT_MIRROR_DONE $(date -u)
# (2)
J=$O/fl_jobs.txt; : > $J
for c in xi_r1 pre_v3; do for i in 0 1 2 3; do
  nm=$c"_c"$i; dd=$O/fl/$nm"__fl"
  echo "[ -f $dd/flt_done.json ] || { rm -rf $dd; $PY -u ft_exec.py flt_run.py --name $nm --card $c --fl general --fl_adapter fl_seat2:FLSeat2 --fl_fix mult,pend,events,cards,phase --deck0 0 --mode greedy --games 50 --seed0 $((8102000 + 50 * i)) --seed_lo 8102000 --seed_hi 8102199 --envs 50 --outdir $O/fl > $L/fl_$nm.log 2>&1; }" >> $J
done; done
xargs -P $PAR -I CMD bash -c CMD < $J
echo FT_FL_DONE $(ls $O/fl/*__fl/flt_done.json 2>/dev/null | wc -l) of 8 jobs $(date -u)
# (3) + (4)
J=$O/pool_jobs.txt; : > $J
for k in general spec2 everlight; do for i in 0 1 2 3 4 5; do
  echo "bash ft_exh.sh $k xi_r1 0.08 $O/exh/$k/p$i $((10 * i)) $((10 * i + 10)) 7000000 $L/exh_$k.p$i.log" >> $J
done; done
echo "[ -f out/gh/ft_g1_xi_r1_t080__ghost_hog26/meta.json ] || nice -n 5 $PY -u gh_run.py --name ft_g1_xi_r1_t080 --card xi_r1 --tau 0.08 --deck hog26 --ghosts 75 --reps 4 --seed0 440300 --envs 20 --threads 2 > $L/ghost.log 2>&1" >> $J
xargs -P $PAR -I CMD bash -c CMD < $J
echo FT_EXH_DONE $(ls $O/exh/*/p*/ft_done 2>/dev/null | wc -l) of 18 chunks $(date -u)
if [ -f out/gh/ft_g1_xi_r1_t080__ghost_hog26/meta.json ] && [ ! -s $O/ghost_analyze.log ]; then
  $PY gh_analyze.py --tag FT_XI --cfgs g1_pre_v3_t080,g1_si_r20_t055,ft_g1_xi_r1_t080 --ref g1_pre_v3_t080 > $O/ghost_analyze.log 2>&1
fi
$PY ft_summary.py $O > $O/summary.txt 2>&1
cat $O/summary.txt
echo ALL_DONE_FT $(date -u)
