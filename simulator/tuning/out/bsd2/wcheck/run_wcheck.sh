cd ~/katacr-reproduction/sim/tuning
PY=~/katacr-reproduction/envs/evt/bin/python
W=out/bsd2/wcheck
for R in 2 1 3; do
  RUNS=$(ls -d out/bsd/gen/r$R/*__* | paste -sd,)
  INIT=bsd_r$((R - 1)); [ $R = 1 ] && INIT=bs_p0
  $PY -u bsd2_train.py --runs $RUNS --init $INIT --out bsd2_wcheck --zero_lost 1 --weights_only $W/on_r$R.npz > $W/on_r$R.log 2>&1
  if [ $R = 2 ]; then
    $PY -u bsd2_train.py --runs $RUNS --init $INIT --out bsd2_wcheck --zero_lost 0 --weights_only $W/off_r$R.npz > $W/off_r$R.log 2>&1
    $PY -u bsd2_wcheck.py --runs $RUNS --init $INIT --off $W/off_r$R.npz --on $W/on_r$R.npz > $W/wcheck_r$R.log 2>&1
  fi
done
echo WCHECK_ALL_DONE >> $W/wcheck_r2.log
