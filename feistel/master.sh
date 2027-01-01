#!/bin/bash
# phase 1: training queue on 2 workers; phase 2: SmallCrush, 2 at a time
cd "$(dirname "$0")/.."
rm -f results/feistel/worker_*.log
feistel/worker.sh 1 & feistel/worker.sh 2 & wait
echo TRAINING_DONE $(date) >> results/feistel/master.log
for pair in "rf_D 2:rf_G 2" "rf_A 2:rf_D 3" "rf_G 3:rf_A 3"; do
  IFS=':' read -r a b <<< "$pair"
  feistel/sc.sh $a 32 & feistel/sc.sh $b 32 & wait
  echo SC_DONE $a $b $(date) >> results/feistel/master.log
done
echo ALL_DONE $(date) >> results/feistel/master.log
