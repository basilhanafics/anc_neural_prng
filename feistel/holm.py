"""Holm correction of the one-sided p-values in results/feistel/stats.json -> results/feistel/holm.json"""
import json, os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
t = json.load(open('results/feistel/stats.json'))['tests']
pv = {k: v['p_one_sided'] for k, v in t.items() if 'p_one_sided' in v}
items = sorted(pv.items(), key=lambda x: x[1]); m = len(items); out = {}; run = 0
for i, (k, p) in enumerate(items): run = max(run, min(1, (m - i) * p)); out[k] = run
json.dump(out, open('results/feistel/holm.json', 'w'), indent=1)
for k, v in out.items(): print(f'{k:32s} raw {pv[k]:.2g}  Holm {v:.2g}')
