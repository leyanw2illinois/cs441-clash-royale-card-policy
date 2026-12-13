#!/bin/bash
# 2026-12-08 usage: run_set.sh NAME CKPT_KEY G0 G1 SEED0 FIX SAMPLE  -> out/dev/NAME (diag on), log out/dev/NAME.log
# CKPT_KEY: gen | spec2 | spec1 | il
case "$2" in
  gen) C=checkpoints/General/checkpoint-step-00000460.pt ;;
  spec2) C=checkpoints/2_6hog_expert/hog26-specialist2.pt ;;
  spec1) C=checkpoints/2_6hog_expert/hog26-specialist1.pt ;;
  il) C=checkpoints/IL/checkpoint-step-00029396.pt ;;
esac
cd $HOME/katacr-reproduction/sim/fl_adapter
mkdir -p out/dev
export FL_FIX="$6" FL_SAMPLE="$7" FL_DIAG=1
exec ./run_exh.sh $HOME/katacr-reproduction/third_party/FirstLight_CR/$C out/dev/$1 $3 $4 $5 out/dev/$1.log
