source $HOME/katacr-reproduction/sim/fl_adapter/env.sh
unset CUDA_VISIBLE_DEVICES
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
FL=$HOME/katacr-reproduction/third_party/FirstLight_CR/checkpoints/General/checkpoint-step-00000460.pt
cd $HOME/katacr-reproduction/sim/tuning
nice -n 10 $PY -u flt_bench.py batch $FL out/flt/bench/cuda $1 $2
