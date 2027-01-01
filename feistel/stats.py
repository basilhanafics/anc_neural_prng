import os as _os; ANC_ROOT = _os.environ.get('ANC_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
"""Aggregate rounds-to-pass and single-round metrics; Mann-Whitney U tests (one-sided) and Cliff's delta.
A run that never passes within the evaluated rounds is censored at RMAX+1 (rank tests handle this)."""
import json, glob, numpy as np
from scipy.stats import mannwhitneyu, spearmanr
def load(tag):
    out = []
    for f in sorted(glob.glob(f'{ANC_ROOT}/results/feistel/rounds_{tag}_s*.json')):
        d = json.load(open(f)); rmax = max(int(k) for k in d['per_round']); seed = d['seed']
        rf = json.load(open(f'{ANC_ROOT}/results/feistel/rf_{tag}_s{seed}.json'))
        out.append(dict(seed=seed, rounds=d['rounds_to_pass'] if d['rounds_to_pass'] is not None else rmax+1, censored=d['rounds_to_pass'] is None,
                        sac_R=rf['single_round']['sac_R_mean'], sac_K=rf['single_round']['sac_K_mean'], bias=rf['single_round']['bias_max'],
                        bob=rf['posthoc_bob_bit_acc'], eve=rf['posthoc_eve_bit_acc']))
    return out
def cliff(a, b): a, b = np.array(a), np.array(b); return float(((a[:, None] > b[None]).sum() - (a[:, None] < b[None]).sum())/(len(a)*len(b)))
S = {}
groups = ['R', 'D', 'A', 'AD', 'AS', 'G', 'P', 'PD', 'R_tanh512', 'D_tanh512', 'A_tanh512', 'AD_tanh512', 'G_tanh512', 'P_tanh512'] + [f'DW_w{w}' for w in ('0', '0.5', '1', '2', '4')]
for g in groups:
    L = load(g)
    if not L: continue
    r = [x['rounds'] for x in L]
    S[g] = dict(n=len(L), rounds=r, rounds_median=float(np.median(r)), rounds_mean=float(np.mean(r)), rounds_min=min(r), rounds_max=max(r), censored=sum(x['censored'] for x in L),
                sac_R=float(np.mean([x['sac_R'] for x in L])), sac_K=float(np.mean([x['sac_K'] for x in L])), bias=float(np.mean([x['bias'] for x in L])),
                posthoc_bob=float(np.mean([x['bob'] for x in L])), posthoc_eve=float(np.mean([x['eve'] for x in L])))
tests = {}
for arch in ('', '_tanh512'):
    pairs = (('A', 'R'), ('AD', 'D'), ('A', 'D'), ('AD', 'R'), ('R', 'D'), ('A', 'G'), ('A', 'P'), ('R', 'G'), ('R', 'P'), ('D', 'G'), ('P', 'G'), ('D', 'P'), ('AD', 'PD'), ('D', 'PD'), ('AS', 'R'), ('AS', 'G'), ('AS', 'P'))
    for a, b in pairs:
        if a+arch not in S or b+arch not in S or S[a+arch]['n'] == 0 or S[b+arch]['n'] == 0: continue
        x, y = S[a+arch]['rounds'], S[b+arch]['rounds']
        p = mannwhitneyu(x, y, alternative='greater').pvalue
        tests[f'{a}{arch} > {b}{arch}'] = dict(p_one_sided=float(p), cliffs_delta=cliff(x, y))
ws, rs, sacs = [], [], []
for w in ('0', '0.5', '1', '2', '4'):
    for x in load(f'DW_w{w}'): ws.append(float(w)); rs.append(x['rounds']); sacs.append(x['sac_R'])
tests['dose: spearman(w_bob, rounds)'] = dict(rho=float(spearmanr(ws, rs)[0]), p=float(spearmanr(ws, rs)[1]))
tests['dose: spearman(w_bob, single-round SAC_R)'] = dict(rho=float(spearmanr(ws, sacs)[0]), p=float(spearmanr(ws, sacs)[1]))
allL = sum((load(g) for g in groups), [])  # every complete run
tests['all runs: spearman(single-round SAC_R, rounds)'] = dict(rho=float(spearmanr([x['sac_R'] for x in allL], [x['rounds'] for x in allL])[0]), p=float(spearmanr([x['sac_R'] for x in allL], [x['rounds'] for x in allL])[1]), n=len(allL))
json.dump(dict(groups=S, tests=tests), open(f'{ANC_ROOT}/results/feistel/stats.json', 'w'), indent=1)
for g in [g for g in groups if g in S]: s = S[g]; print(f"{g:12s} n={s['n']:2d} rounds {s['rounds']} median {s['rounds_median']:.0f}  SAC_R {s['sac_R']:.3f} SAC_K {s['sac_K']:.3f} bias {s['bias']:.3f} bob {s['posthoc_bob']:.3f} eve {s['posthoc_eve']:.3f}")
for k, v in tests.items(): print(k, {a: (round(b, 6) if isinstance(b, float) else b) for a, b in v.items()})
