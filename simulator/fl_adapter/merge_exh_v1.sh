#!/bin/bash
# 2026-12-08: merge the per-process outputs of run_exh_v1.sh and summarise (exh_analyze.py + diag_analyze.py)
cd $HOME/katacr-reproduction/sim/fl_adapter
P=$HOME/katacr-reproduction/envs/evt/bin/python
for n in general spec2; do
  cat out/exh_${n}_v1/p*/games.jsonl > out/exh_${n}_v1/games.jsonl
  cat out/exh_${n}_v1/p*/diag.jsonl > out/exh_${n}_v1/diag.jsonl
done
{ $P exh_analyze.py general_v1 out/exh_general_v1/games.jsonl
  $P exh_analyze.py spec2_v1 out/exh_spec2_v1/games.jsonl
  $P diag_analyze.py out/exh_general_v1 out/exh_spec2_v1; } > exh_summary_v1.txt 2>&1
cat exh_summary_v1.txt
