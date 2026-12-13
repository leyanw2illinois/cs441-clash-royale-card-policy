# $1 = vs (learner deck k vs FL Hog 2.6) or flplays (FL plays deck k with its forms, learner the same deck)
cd $HOME/katacr-reproduction/sim/tuning
PY=$HOME/katacr-reproduction/envs/evt/bin/python
export OMP_NUM_THREADS=1
R="--seed_lo 465000 --seed_hi 469999 --outdir out/flt/dev/decks_$1 --mode greedy --card bs_p0"
for k in 1 2 3 4 5 6 7 8 9; do
  if [ $1 = vs ]; then nice -n 10 $PY -u flt_run.py --name d$k --deck0 $k --games 4 --envs 4 --seed0 $((465500 + 10 * k)) $R > out/flt/dev/decks_$1.d$k.log 2>&1
  else nice -n 10 $PY -u flt_run.py --name d$k --deck0 $k --fl_deck $k --games 6 --envs 6 --seed0 $((465600 + 10 * k)) $R > out/flt/dev/decks_$1.d$k.log 2>&1; fi
  echo deck $k rc $?
done
echo DECKS_DONE
