#!/bin/bash
# hyb (2026-12-11): runs of the hybrid experiment in chunks (resumable: hyb_run.py skips runs with hyb_done.json;
# a killed chunk restarts from scratch).  usage: bash hyb_go.sh dev|conf [PAR]
cd ~/katacr-reproduction/sim/tuning
PY=../../envs/evt/bin/python
PAR=$2
[ -z "$PAR" ] && PAR=7
mkdir -p out/hyb/logs
if [ "$1" = dev ]; then
  JOBS=out/hyb/logs/jobs_dev.txt
  : > $JOBS
  for c in 0 1 2; do
    lo=$((236000 + 64 * c)); hi=$((lo + 63))
    for a in A B F X; do echo "--name $a""_gen_c$c --agent $a --opp general --seat 0 --rule 16000 --lo $lo --hi $hi" >> $JOBS; done
    echo "--name A2_gen_c$c --agent A --opp general --seat 0 --rule 19000 --lo $lo --hi $hi" >> $JOBS
  done
  for s in 0 1; do
    for a in A B F X; do echo "--name $a""_mir_s$s --agent $a --opp xi_r1 --seat $s --rule 16000 --lo 299500 --hi 299599" >> $JOBS; done
    echo "--name A2_mir_s$s --agent A --opp xi_r1 --seat $s --rule 19000 --lo 299500 --hi 299599" >> $JOBS
  done
elif [ "$1" = conf ]; then
  JOBS=out/hyb/logs/jobs_conf.txt
  : > $JOBS
  for c in 0 1 2 3; do
    lo=$((8102200 + 50 * c)); hi=$((lo + 49))
    for a in A X F; do echo "--name c_$a""_gen_c$c --agent $a --opp general --seat 0 --rule 16000 --lo $lo --hi $hi" >> $JOBS; done
  done
fi
[ -z "$ENVS" ] && ENVS=32
[ -z "$SKIP" ] && SKIP=NONE_SKIPPED
export JAVA_TOOL_OPTIONS=-Xmx1g
grep -v -E -- "--name ($SKIP) " $JOBS | sed "s/$/ --envs $ENVS/" | xargs -P $PAR -L 1 sh -c 'n=$(echo "$@" | cut -d" " -f2); nice -n 10 timeout 3h '$PY' -u hyb_run.py "$@" > out/hyb/logs/$n.log 2>&1; echo "$n rc $?" >> out/hyb/logs/go_rc.txt' sh
echo GO_DONE $1 >> out/hyb/logs/go_rc.txt
