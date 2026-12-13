#!/bin/zsh
cd "$(dirname "$0")/.."
PY=~/venvs/katacr-mac/bin/python
for cfg in "abl_indep --pos-mode indep" "abl_hogonly --train-decks hog"; do
  name=${cfg%% *}; flags=${cfg#* }
  $PY train.py --name ${name}_f0 --only-fold 0 --epochs 30 --device cpu ${=flags} > out/${name}_f0.log 2>&1
done
