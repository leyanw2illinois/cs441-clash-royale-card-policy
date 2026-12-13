cd $HOME/katacr-reproduction/sim/tuning
PY=$HOME/katacr-reproduction/envs/evt/bin/python
export OMP_NUM_THREADS=1
R="--seed_lo 465000 --seed_hi 469999 --outdir out/flt/dev/decks_flplain --mode greedy --card bs_p0"
for k in 1 5 8; do nice -n 10 $PY -u flt_run.py --name d$k --deck0 $k --fl_deck $k --fl_plain --games 6 --envs 6 --seed0 $((465600 + 10 * k)) $R > out/flt/dev/decks_flplain.d$k.log 2>&1; echo deck $k rc $?; done
echo DECKS_DONE
