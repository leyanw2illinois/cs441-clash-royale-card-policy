#!/bin/zsh
cd "$(dirname "$0")/.."
PY=~/venvs/katacr-mac/bin/python
$PY train.py --name main_cv --epochs 30 > out/main_cv.log 2>&1
$PY train.py --name main_byplayer --by player --epochs 30 > out/main_byplayer.log 2>&1
