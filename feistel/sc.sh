#!/bin/bash
# usage: sc.sh KIND SEED ROUNDS -> SmallCrush on the generator stream
cd "$(dirname "$0")/.."
python3 -W ignore feistel/tstream.py $1 $2 $3 7 1 | ./tu small "nf_$1_s$2_r$3" > results/feistel/smallcrush_$1_s$2_r$3.txt 2>&1
