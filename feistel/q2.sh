#!/bin/bash
cd "$(dirname "$0")/.."
for j in "D 1" "D 2" "D 3" "A 1" "A 2" "A 3"; do python3 -W ignore feistel/rf_train.py $j 6000 >> results/feistel/rf_q2.log 2>&1; done
