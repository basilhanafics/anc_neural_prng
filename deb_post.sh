#!/bin/bash
cd "$(dirname "$0")"
while [ ! -f models/deb_s1.pt ]; do sleep 30; done
python3 deb_attacks.py 1 > logs/deb_attacks.txt 2>&1
python3 -c "
import battery, json
res = [battery.run('python3 stream.py deb:1:7', b, 'deb_s1') for b in ('small', 'alphabit')]
json.dump(res, open('results/battery/deb_s1.json', 'w'), indent=1)
for r in res: print(r['battery'], r['n_fail'], r['n_stats'], r['fails'][:4])
" >> logs/deb_attacks.txt 2>&1
echo DEB_POST_DONE >> logs/deb_attacks.txt
