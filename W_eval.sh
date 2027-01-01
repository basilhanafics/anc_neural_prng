#!/bin/bash
cd "$(dirname "$0")"
# evaluate each W model as soon as it exists; stop after W_DONE and all evaluated
while true; do
  for f in models/Waa_s*.pt models/Whard*_s*.pt; do [ -f "$f" ] || continue
    b=$(basename $f .pt); t=${b%_s*}; s=${b##*_s}
    [ -f results/model/${b}.json ] || python3 evaluate.py model $t $s >> logs/W_eval.txt 2>&1
  done
  grep -q W_DONE logs/W_conv.txt 2>/dev/null && break; sleep 30
done
conv=$(sed -n 's/converged: //p' logs/W_conv.txt | awk '{print $1}')
if [ -n "$conv" ]; then
  for t in Waa Whard1 Whard4; do python3 evaluate.py nextblock anc:$t:$conv 100 >> logs/W_eval.txt 2>&1; python3 keyrec_analysis.py $t $conv >> logs/keyrec.txt 2>&1; done
fi
echo W_EVAL_DONE >> logs/W_eval.txt
