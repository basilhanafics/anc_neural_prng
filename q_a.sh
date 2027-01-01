#!/bin/bash
cd "$(dirname "$0")"
for m in aa:4 aa:6 aa:8 aa:10 hard1:1 hard1:4 hard1:6 hard1:8 hard1:10; do t=${m%%:*}; s=${m##*:}
  [ -f results/nextblock/anc_${t}_${s}.json ] || python3 evaluate.py nextblock anc:$t:$s 100 >> logs/nb_all.txt 2>&1
  [ -f results/kr50/${t}_s${s}.json ] || python3 kr50.py $t $s >> logs/kr50.txt 2>&1; done
echo QA_DONE >> logs/kr50.txt
