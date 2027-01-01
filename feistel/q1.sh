#!/bin/bash
cd "$(dirname "$0")/.."
for j in "R 1" "R 2" "R 3" "AD 1" "AD 2" "AD 3"; do python3 -W ignore feistel/rf_train.py $j 6000 >> results/feistel/rf_q1.log 2>&1; done
