source $HOME/katacr-reproduction/sim/fl_adapter/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 FL_FIX=mult,pend,events,cards,phase CUDA_VISIBLE_DEVICES=0
FL=$HOME/katacr-reproduction/third_party/FirstLight_CR/checkpoints/General/checkpoint-step-00000460.pt
cd $HOME/katacr-reproduction/sim/tuning
nice -n 10 $PY -u flt_bench.py profile $FL out/flt/bench/$1 465000 $1
