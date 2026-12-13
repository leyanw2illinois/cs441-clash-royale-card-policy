#!/bin/sh
cd ~/katacr-reproduction/course/fl
PY=../../envs/evt/bin/python
$PY tfm2.py > tfm2.log 2>&1 &
TP=$!
$PY lgb2.py > lgb2.log 2>&1
wait $TP
cp feat2.py card_cost.json deploy/ && cp ../src/features.py deploy/course_features.py && cp deploy_predict.py deploy/predict.py
$PY check_deploy.py > deploy_check.log 2>&1
$PY report2.py > report2.log 2>&1
echo ALL_DONE_A2
