#!/bin/bash
# Self-play training with automatic resume after a crash: bash sp_loop.sh RUN [selfplay.py options]
cd ~/katacr-reproduction/sim/tuning
RUN=$1; shift
mkdir -p out/selfplay
for i in $(seq 1 50); do
  ~/katacr-reproduction/envs/evt/bin/python -u selfplay.py --run $RUN --resume "$@" >> out/selfplay/$RUN.log 2>&1
  rc=$?
  echo "EXIT rc=$rc $(date -u)" >> out/selfplay/$RUN.log
  [ $rc -eq 0 ] && break
  sleep 30
done
