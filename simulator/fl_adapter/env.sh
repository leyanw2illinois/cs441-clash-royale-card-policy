# source me: FirstLight policy env (CPU, 3 threads)
export FL_ROOT=$HOME/katacr-reproduction/third_party/FirstLight_CR
export PY=$HOME/katacr-reproduction/envs/evt/bin/python
export PYTHONPATH=$FL_ROOT:$HOME/katacr-reproduction/third_party/fl_pylib
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 CUDA_VISIBLE_DEVICES=
