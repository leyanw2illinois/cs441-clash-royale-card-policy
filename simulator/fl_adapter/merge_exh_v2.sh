#!/bin/bash
# 2026-12-09: merge run_exh_v2.sh outputs and summarise (exh_analyze.py + diag_analyze.py) -> exh_summary_v2.txt
cd $HOME/katacr-reproduction/sim/fl_adapter
P=$HOME/katacr-reproduction/envs/evt/bin/python
D=out/exh_everlight_v2
cat $D/p*/games.jsonl > $D/games.jsonl
cat $D/p*/diag.jsonl > $D/diag.jsonl
{ $P exh_analyze.py everlight_v2 $D/games.jsonl
  $P diag_analyze.py $D
  $P ev_diag_extra.py $D; } > exh_summary_v2.txt 2>&1
cat exh_summary_v2.txt
