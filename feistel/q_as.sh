#!/bin/bash
cd "$(dirname "$0")/.."
for s in 1 2 3; do python3 -W ignore feistel/rf_train.py AS $s 6000 >> results/feistel/as.log 2>&1; python3 -W ignore feistel/rf_eval.py AS $s >> results/feistel/as.log 2>&1; done
echo DONE >> results/feistel/as.log
