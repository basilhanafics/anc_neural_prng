#!/bin/bash
cd "$(dirname "$0")"
while ! grep -q QA_DONE logs/kr50.txt; do sleep 20; done
for m in gan:3 gan:2 gan:1 paper:4 paper:1 hard0.25:4; do t=${m%%:*}; s=${m##*:}
  if [ $t != gan ] && [ ! -f results/nextblock/anc_${t}_${s}.json ]; then echo '{}' > results/nextblock/anc_${t}_${s}.json
     python3 evaluate.py nextblock anc:$t:$s 100 >> logs/nb_all.txt 2>&1; fi
  if [ ! -f results/kr50/${t}_s${s}.json ]; then echo '{}' > results/kr50/${t}_s${s}.json; python3 kr50.py $t $s >> logs/kr50.txt 2>&1; fi
done
echo QC_DONE >> logs/kr50.txt
