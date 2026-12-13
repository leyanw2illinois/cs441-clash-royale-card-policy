#!/bin/bash
# rs3 step 3 (run by rs3_go.sh only if out/rs3/RULE_MET): distil the best rs3 search arm (best response to a known
# opponent) into the card model.  xi pipeline: generation = xi_r1 + best arm vs FL General, seeds 297000-297599 (50 x 12
# games, gated, 8 h cap), train from xi_r1 with xi_train.py (search rows of this generation + all existing xi mirror labels, human leash
# as xi), candidate rs3_r1 (event_policy/out/rs3_r1.pt, new file), gate = flt_gate FL 236000-236191 + 10-deck mirror vs
# pre_v3 (as xi), Hog-mirror head to head vs xi_r1 (192000-192099, both seats), xi_decide vs xi_r1.  Resumable.
cd ~/katacr-reproduction/sim/tuning || exit 1
PY=~/katacr-reproduction/envs/evt/bin/python
EP=~/katacr-reproduction/event_policy/out
O=out/rs3/distill
L=$O/logs
mkdir -p $O/gen $O/gate $O/ckpt $L
BEST=$(head -1 out/rs3/RULE_MET)
echo "== rs3_distill start $(date -u +%FT%T) best arm $BEST"

# 00:4x: generation capped at 8 h wall: 50 chunks x 12 games on up to 12 processes (GPU-call bound, see
# out/rs3/prof), searches gated by p_top1 < CUT (default 0.38, about 22 % of play decisions; file out/rs3/GEN_CUT
# overrides), FL states copied with rs3_fast.clone_fast.  A chunk is only STARTED before start + 6.5 h (a 12-game chunk
# takes about 1.5 h at 12-way load, so the last ones end by about 8 h; kept in $O/gen_deadline across restarts); training uses every finished chunk.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CUT=0.38; [ -f out/rs3/GEN_CUT ] && CUT=$(head -1 out/rs3/GEN_CUT)
if [ ! -f $O/DONE_GEN ]; then
  [ -f $O/gen_deadline ] || echo $(( $(date +%s) + 6 * 3600 + 1800 )) > $O/gen_deadline
  DL=$(cat $O/gen_deadline)
  : > $O/jobs_gen.txt
  for i in $(seq 0 49); do
    s=$((297000 + 12 * i))
    [ -f $O/gen/g$i/xi_done.json ] && continue
    echo "g$i rs3_gen.py --arm $BEST --cut $CUT --name g$i --games 12 --seed0 $s --outdir $O/gen" >> $O/jobs_gen.txt
  done
  echo "== generation: $(grep -c . $O/jobs_gen.txt) chunks to run, cut $CUT, start deadline $(date -u -d @$DL +%T)"
  xargs -P 12 -L 1 bash -c 'n=$0; [ "$(date +%s)" -lt '"$DL"' ] || { echo "job $n skipped (deadline)"; exit 0; }; nice -n 10 '"$PY"' "$@" > out/rs3/distill/logs/$n.log 2>&1; echo "job $n rc $? $(date -u +%T)"' < $O/jobs_gen.txt
  NG=$(ls $O/gen/*/xi_done.json 2>/dev/null | wc -l)
  [ "$NG" -ge 1 ] || { echo "distill generation produced nothing"; exit 1; }
  echo "$NG of 50 chunks (12 games each) finished; cut $CUT" > $O/gen_summary.txt
  grep -h RS3_GATE $L/g*.log | cut -c1-200 >> $O/gen_summary.txt
  touch $O/DONE_GEN; echo "== DONE_GEN $(date -u +%T) ($NG chunks)"
fi

if [ ! -f $EP/rs3_r1.pt ]; then
  DATA=$( (for d in $O/gen/*/; do [ -f $d/xi_done.json ] && ls $d/labels.npz; done; ls out/xi/full/gen/r*/m*/labels.npz) | paste -sd,)
  if [ ! -f $O/ckpt/xi_rs3_r1.pt ]; then
    nice -n 10 $PY -u xi_train.py --data $DATA --init $EP/xi_r1.pt --out xi_rs3_r1 --steps 0 --report_dir $O \
      --ckpt_dir $O/ckpt > $L/train.log 2>&1 || { tail -3 $L/train.log; exit 1; }
  fi
  [ -f $EP/rs3_r1.pt ] || cp -n $O/ckpt/xi_rs3_r1.pt $EP/rs3_r1.pt
  echo "== TRAINED rs3_r1 $(date -u +%T)"; grep "^XI data" $L/train.log | cut -c1-300
fi

[ -e $O/gate/pre_v3 ] || ln -s "$(readlink -f out/xi/full/gate/pre_v3)" $O/gate/pre_v3
[ -e $O/gate/xi_r1 ] || ln -s "$(readlink -f out/xi/full/gate/xi_r1)" $O/gate/xi_r1
if [ ! -f $O/gate/rs3_r1/gate.json ]; then
  $PY -u flt_gate.py --cand $EP/rs3_r1.pt --dir $O/gate/rs3_r1 --seed_lo 140000 --seed_hi 236191 --fl general \
    --fl_seed0 236000 --fl_games 192 --chunk 64 --mirror_base 190000 --mirror_games 100 --decks 0,1,2,3,4,5,6,7,8,9 \
    --par 4 --reference >> $L/gate.log 2>&1 || { tail -3 $L/gate.log; exit 1; }
fi
for s in 0 1; do
  SW=""; [ $s = 1 ] && SW=--swap
  d=$O/gate/rs3_r1/vsprev/vp.s$s"__vs"
  [ -f $d/bsd_run.json ] || { rm -rf $d; $PY -u bsd_run.py --name vp.s$s --opp vs --card $EP/rs3_r1.pt --card1 $EP/xi_r1.pt \
    --deck0 0 --deck1 0 --games 100 --seed0 192000 --envs 100 $SW --outdir $O/gate/rs3_r1/vsprev > $L/vp.s$s.log 2>&1; } &
done
wait
$PY xi_decide.py --gate $O/gate --cand rs3_r1 --acc xi_r1 > $L/decide.log 2>&1
grep "^XI_GATE\|^XI_DECISION" $L/decide.log | cut -c1-300 | tee out/rs3/summary_3.txt
touch $O/DONE_DISTILL; echo "== DONE_DISTILL $(date -u +%T)"
