#!/bin/sh
cd ~/katacr-reproduction/course/fl
PY=../../envs/evt/bin/python
$PY tfm.py > tfm.log 2>&1 &
TP=$!
for c in 60 0 30 90 120 180; do $PY tab.py $c > tab_$c.log 2>&1; done
wait $TP
$PY report.py > report.log 2>&1
echo ALL_DONE_A
