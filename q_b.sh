#!/bin/bash
cd "$(dirname "$0")"
while pgrep -f "lr_sweep.py L 3e-4 2" >/dev/null; do sleep 20; done
python3 lr_sweep.py L 1e-4 1 20000 > logs/lr_L_1e-4_s1.txt 2>&1
python3 lr_sweep.py W 3e-4 1 20000 > logs/lr_W_3e-4_s1.txt 2>&1
for m in hard4:1 hard4:4 hard4:6 hard4:8 hard4:10 hard0.25:1 hard0.25:4 paper:1 paper:4 gan:1 gan:2 gan:3; do t=${m%%:*}; s=${m##*:}
  if [ $t != gan ]; then [ -f results/nextblock/anc_${t}_${s}.json ] || python3 evaluate.py nextblock anc:$t:$s 100 >> logs/nb_all.txt 2>&1; fi
  [ -f results/kr50/${t}_s${s}.json ] || python3 kr50.py $t $s >> logs/kr50.txt 2>&1; done
echo QB_DONE >> logs/kr50.txt
