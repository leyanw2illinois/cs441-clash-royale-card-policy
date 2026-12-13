#!/usr/bin/env bash
# after ft7_hog: ft8_opp (opponent features) and ft8_ctrl (same steps, base) from ft7_hog e2
cd "$HOME/katacr-reproduction"
while pgrep -f "run_ft7.sh" > /dev/null; do sleep 60; done
setup/run_hog.sh ft8_opp ft7_hog 2 opp 2
setup/run_hog.sh ft8_ctrl ft7_hog 2 base 2
echo "queue done $(date -u)"
