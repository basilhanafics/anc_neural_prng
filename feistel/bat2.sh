#!/bin/bash
# usage: bat2.sh SEED R NBITS -> Alphabit
cd "$(dirname "$0")/.."
feistel/fgen2 weights/aa_s$1.bin feistel/sk_s$1_r$2_k7.bin $2 5 0 | ./tu alphabit "fe_s$1_r$2" $3 > results/feistel/tu_s$1_r$2_alphabit_$3.txt 2>&1
