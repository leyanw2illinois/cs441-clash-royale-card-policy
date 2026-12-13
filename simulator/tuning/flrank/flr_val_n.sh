#!/bin/bash
# flrank 2026-12-11: replay check of every game in the given runs, both seats, engine ${ENGINE:-svc} (device ${DEV:-cpu});
# P parallel jobs; results out/flrank/${VDIR:-validate}/ref_<seed>_s<K>_<engine>.json (skips existing ones)
# flr_val_n.sh = flr_val.sh limited to the first NMAX games of each run (2026-12-11)
# usage: [NMAX=8 ENGINE=batch DEV=cuda P=2 VDIR=validate_b1] flr_val.sh RUN_DIR...
cd $HOME/katacr-reproduction/sim/tuning/flrank
PY=$HOME/katacr-reproduction/envs/evt/bin/python
E=${ENGINE:-svc}
DV=${DEV:-cpu}
VD=${VDIR:-validate}
mkdir -p ../out/flrank/$VD
for d in "$@"; do
  for s in $($PY -c "import json,sys;[print(x) for x in sorted(json.loads(l)['seed'] for l in open(sys.argv[1]))]" $d/acts.jsonl | head -n ${NMAX:-100000}); do
    for k in 0 1; do
      [ -f ../out/flrank/$VD/ref_${s}_s${k}_$E.json ] || echo "$d $s $k"
    done
  done
done | OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 xargs -P ${P:-2} -L 1 sh -c 'nice -n 19 timeout 2h '$PY' -u flr_ref.py --run $0 --seed $1 --seat $2 --engine '$E' --device '$DV' --vdir '$VD' >> ../out/flrank/'$VD'/ref_$1_s$2_'$E'.log 2>&1'
echo VAL_DONE
