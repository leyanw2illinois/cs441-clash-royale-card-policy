#!/bin/bash
set -e
cd $HOME/katacr-reproduction
envs/policy/bin/python -m venv envs/evt
envs/evt/bin/pip install --quiet --upgrade pip
envs/evt/bin/pip install --quiet numpy torch
envs/evt/bin/python -c "import torch; print('TORCH', torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
echo SETUPDONE
