#!/bin/bash
# pops one line at a time from feistel/jobs.txt: "train args|eval tag|seed"
cd "$(dirname "$0")/.."
while true; do
  line=$(flock feistel/jobs.lock bash -c 'l=$(head -1 feistel/jobs.txt); [ -n "$l" ] && sed -i 1d feistel/jobs.txt; echo "$l"')
  [ -z "$line" ] && break
  IFS='|' read -r targs tag seed <<< "$line"
  python3 -W ignore feistel/rf_train.py $targs >> results/feistel/worker_$1.log 2>&1
  python3 -W ignore feistel/rf_eval.py $tag $seed >> results/feistel/worker_$1.log 2>&1
done
echo DONE >> results/feistel/worker_$1.log
