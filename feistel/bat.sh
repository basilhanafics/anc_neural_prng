#!/bin/bash
# usage: bat.sh SEED R  -> Rabbit and Alphabit on 2^28 bits
cd "$(dirname "$0")/.."
for b in rabbit alphabit; do
  feistel/fgen2 weights/aa_s$1.bin feistel/sk_s$1_r$2_k7.bin $2 5 0 | ./tu $b "fe_s$1_r$2" 268435456 > results/feistel/tu_s$1_r$2_$b.txt 2>&1
done
