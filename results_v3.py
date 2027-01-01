import json, glob, os, re, numpy as np
from scipy import stats
def L(f): return json.load(open(f))
out = {}
# all-seed next-block
nb = {}
for f in glob.glob('results/nextblock/anc_*.json'):
    r = L(f)
    if 'mlp_acc' not in r: continue
    m = re.match(r'anc_(.+)_(\d+)$', os.path.basename(f)[:-5]); nb.setdefault(m.group(1), {})[int(m.group(2))] = r
out['nextblock'] = {t: dict(seeds=sorted(v), mlp=[float(np.mean([x['mlp_acc'][0] for x in v.values()])), float(np.std([x['mlp_acc'][0] for x in v.values()]))],
                    mlp_min=float(min(x['mlp_acc'][0] for x in v.values())), copy=[float(np.mean([x['copy_prev_acc'] for x in v.values()])), float(np.std([x['copy_prev_acc'] for x in v.values()]))])
                    for t, v in nb.items()}
# key recovery 40 targets per model
kr = {}
for f in glob.glob('results/kr50/*.json'):
    r = L(f)
    if '32' not in r: continue
    t, s = os.path.basename(f)[:-5].rsplit('_s', 1); kr.setdefault(t, {})[int(s)] = {k: np.array(v) for k, v in r['32'].items()}
kv = {}
for t, v in kr.items():
    fut = np.concatenate([x['future_bit_acc'] for x in v.values()]); key = np.concatenate([x['key_bit_acc'] for x in v.values()])
    base = np.concatenate([np.maximum.reduce([x['base_copy_last'], x['base_majority'], x['base_random_key']]) for x in v.values()])
    sens = np.concatenate([1 - x['base_random_key'] for x in v.values()])
    adv = fut - base
    kv[t] = dict(seeds=sorted(v), n_targets=int(len(fut)), future=[float(fut.mean()), float(fut.std())], key_bits=[float(key.mean()), float(key.std())],
                 frac_targets_future_ge_99=float((fut >= 0.99).mean()), frac_full_key=float((key == 1).mean()), best_keyfree_baseline=float(base.mean()),
                 advantage_over_baseline=[float(adv.mean()), float(adv.std())], key_sensitivity=float(sens.mean()),
                 wilcoxon_p_adv_gt_0=float(stats.wilcoxon(adv, alternative='greater').pvalue) if np.any(adv != 0) else None)
out['key_recovery'] = kv
allsens = np.concatenate([1 - x['base_random_key'] for t, v in kr.items() if t != 'gan' for x in v.values()])
alladv = np.concatenate([x['future_bit_acc'] - np.maximum.reduce([x['base_copy_last'], x['base_majority'], x['base_random_key']]) for t, v in kr.items() if t != 'gan' for x in v.values()])
out['sensitivity_vs_advantage_spearman'] = [float(x) for x in stats.spearmanr(allsens, alladv)] if len(allsens) > 5 else None
out['extraction'] = {os.path.basename(f)[:-5]: L(f) for f in glob.glob('results/extraction/*.json')}
out['prop2'] = L('results/prop2.json')
lr = {}
for f in glob.glob('logs/lr_*.txt'):
    rows = [eval(l) for l in open(f) if l.startswith('{')]
    if rows: lr[os.path.basename(f)[3:-4]] = dict(steps=rows[-1]['step'], bob_err=rows[-1]['bob_err'], best_bob_err=min(r['bob_err'] for r in rows))
out['lr_sweep'] = lr
json.dump(out, open('results/v3_summary.json', 'w'), indent=1)
for k in ('nextblock', 'key_recovery', 'sensitivity_vs_advantage_spearman', 'lr_sweep'):
    print(k, json.dumps(out[k], indent=0)[:2500])
