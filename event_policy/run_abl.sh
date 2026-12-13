#!/bin/bash
cd ~/katacr-reproduction/event_policy
../envs/evt/bin/python abl_prep.py --out cache/abl_hf.npz --procs 5
echo "exit code $?"
echo ABL_DONE
