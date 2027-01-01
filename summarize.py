"""Collect all results into results/summary.json and draw figures into figs/."""
import json, glob, re, os, numpy as np, torch, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
import gens, anc
R = {}
def L(f): return json.load(open(f))
# ---- models ----
models = {os.path.basename(f)[:-5]: L(f) for f in glob.glob('results/model/*.json')}
R['models'] = models
def grp(prefix): return {k: v for k, v in models.items() if re.match(prefix + r'_s\d+$', k)}
conv = {}
for tag in ['paper', 'aa', 'hard0.25', 'hard1', 'hard4', 'Waa', 'Whard1', 'Whard4']:
    g = grp(re.escape(tag))
    if not g: continue
    c = list(g.values()) if 'hard' in tag else [v for v in g.values() if v.get('converged')]   # hardened: report every fine-tuned model
    def ms(key, sub=None):
        x = [(v[key][sub] if sub else v[key]) for v in c if key in v]
        return [float(np.mean(x)), float(np.std(x)), len(x)] if x else None
    conv[tag] = dict(n=len(g), n_conv=len(c), seeds_conv=sorted(int(k.split('_s')[1]) for k, v in g.items() if v.get('converged')),
                     bob=ms('bob_acc'), eve_co=ms('eve_cotrained_acc'), eve_ph=ms('eve_posthoc_acc'),
                     key_flip=ms('diffusion', 'key_flip'), ctr_flip=ms('diffusion', 'ctr_bit_flip'), next_ctr=ms('diffusion', 'next_counter'),
                     max_bias=ms('diffusion', 'max_abs_bit_bias'), mean_bias=ms('diffusion', 'mean_abs_bit_bias'))
    kr = {}
    for n in ('4', '32'):
        rows = [v['key_recovery'][n] for v in c if 'key_recovery' in v]
        if rows: kr[n] = {m: float(np.mean([np.mean(r[m]) for r in rows])) for m in rows[0]}
    conv[tag]['key_recovery'] = kr
gg = grp('gan')
if gg:
    conv['gan'] = dict(n=len(gg), key_flip=[float(np.mean([v['diffusion']['key_flip'] for v in gg.values()])), 0, len(gg)],
        ctr_flip=[float(np.mean([v['diffusion']['ctr_bit_flip'] for v in gg.values()])), 0, len(gg)],
        next_ctr=[float(np.mean([v['diffusion']['next_counter'] for v in gg.values()])), 0, len(gg)],
        max_bias=[float(np.mean([v['diffusion']['max_abs_bit_bias'] for v in gg.values()])), 0, len(gg)],
        key_recovery={n: {m: float(np.mean([np.mean(v['key_recovery'][n][m]) for v in gg.values()])) for m in next(iter(gg.values()))['key_recovery'][n]} for n in ('4', '32')})
R['by_variant'] = conv
# ---- AES diffusion reference ----
def aes_diff(n=5000, seed=0):
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    rng = np.random.default_rng(seed); kf = []; nc = []; cf = []
    def enc(k, x): return np.unpackbits(np.frombuffer(Cipher(algorithms.AES(k), modes.ECB()).encryptor().update(x), np.uint8))
    for _ in range(n):
        k = bytearray(rng.bytes(16)); x = int(rng.integers(0, 2**62)); xb = x.to_bytes(16, 'big'); y = enc(bytes(k), xb)
        k2 = bytearray(k); j = int(rng.integers(0, 128)); k2[j//8] ^= 128 >> (j % 8); kf.append((enc(bytes(k2), xb) != y).mean())
        nc.append((enc(bytes(k), (x+1).to_bytes(16, 'big')) != y).mean())
        j = int(rng.integers(0, 64)); cf.append((enc(bytes(k), (x ^ (1 << j)).to_bytes(16, 'big')) != y).mean())
    return dict(key_flip=float(np.mean(kf)), next_counter=float(np.mean(nc)), ctr_bit_flip=float(np.mean(cf)))
R['aes_diffusion'] = aes_diff()
# ---- the manuscript's original test: chi-square on 256 bytes, 256 bins ----
def orig_test(make, trials=1000):
    g = make(); b = np.packbits(g.blocks(0, trials*32), axis=1).ravel()   # 256 bytes per trial
    ok = 0
    for i in range(trials):
        f = np.bincount(b[i*256:(i+1)*256], minlength=256); ok += stats.chi2.sf(((f-1)**2).sum(), 255) > 0.05
    big = stats.chisquare(np.bincount(b, minlength=256)).pvalue
    return dict(pass_rate=ok/trials, pooled_bytes=len(b), pooled_p=float(big))
ot = {}
specs = {'AES-128-CTR': lambda: gens.AESCTR(3), 'ChaCha20': lambda: gens.ChaCha(3), 'MT19937': lambda: gens.NPGen(3, 'MT19937'),
         'PCG64': lambda: gens.NPGen(3, 'PCG64'), 'LCG-32': lambda: gens.LCGfast(3)}
for tag, s in [('aa', 1), ('paper', 1), ('hard0.25', 1), ('hard1', 1), ('hard4', 1)]:
    if os.path.exists(f'models/{tag}_s{s}.pt'): specs[f'{tag}_s{s}'] = (lambda t=tag, s=s: gens.ANC(t, s, 7))
if os.path.exists('models/gan_s1.pt'): specs['gan_s1'] = lambda: gens.GAN(1, 7)
class Counter:   # the sequence 0..255 repeated: a non-random positive control
    def blocks(s, st, n): return np.unpackbits((np.arange(st*8, (st+n)*8) % 256).astype(np.uint8).reshape(n, 8), axis=1)
specs['Counter 0..255 (non-random)'] = lambda: Counter()
for k, mk in specs.items(): ot[k] = orig_test(mk)
if os.path.exists('results/original_test_scaled.json'): ot.update({k: dict(pass_rate=v) for k, v in L('results/original_test_scaled.json').items()})
R['original_test'] = ot
# ---- batteries ----
def classify(line):
    p = line.split()[-1]; tail = ' '.join(line.split()[-3:])
    if 'eps' in tail: return 'clear'
    try:
        v = float(p) if '-' not in tail.split()[-2:-1] else 1 - float(p)
    except Exception: return 'clear'
    if '1 -' in tail: v = 1 - float(p)
    return 'clear' if (v < 1e-6 or v > 1 - 1e-6) else 'borderline'
bat = {}
for f in glob.glob('results/battery/*.json'):
    for r in L(f):
        c = [classify(x) for x in r['fails']]
        bat.setdefault(r['label'], {})[r['battery']] = dict(n_stats=r['n_stats'], clear=c.count('clear'), borderline=c.count('borderline'), fails=r['fails'])
R['battery'] = bat
# ---- next block ----
R['nextblock'] = {os.path.basename(f)[:-5]: L(f) for f in glob.glob('results/nextblock/*.json')}
# ---- key recovery scaling / landscape ----
R['keyrec'] = {os.path.basename(f)[:-5]: L(f) for f in glob.glob('results/keyrec/*.json')}
# ---- De Bernardi reproduction ----
R['deb'] = {os.path.basename(f)[:-5]: L(f) for f in glob.glob('results/deb/*.json')}
for k, v in R['deb'].items():
    if 'next_block' in v: R['nextblock']['deb_' + k.split('_s')[1]] = v['next_block']
R['lstm'] = {os.path.basename(f)[:-5]: L(f) for f in glob.glob('results/lstm/*.json')}
if 'lstm_s1' in R['lstm']: R['nextblock']['lstm_1'] = R['lstm']['lstm_s1']['next_block']
for f in ('results/v3_summary.json', 'results/prop2.json'):
    if os.path.exists(f): R[os.path.basename(f)[:-5]] = L(f)
nb = R['nextblock']
# ---- throughput ----
if os.path.exists('results/throughput.json'): R['throughput'] = L('results/throughput.json')
for k, v in R['deb'].items():
    if 'throughput_mbit_s_numpy' in v: R.setdefault('throughput', {})['De Bernardi reproduction (NumPy, float64)'] = v['throughput_mbit_s_numpy']
json.dump(R, open('results/summary.json', 'w'), indent=1)
# ---- figures ----
os.makedirs('figs', exist_ok=True)
plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans'})
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for s in range(1, 11):
    f = f'models/aa_s{s}_log.json'
    if not os.path.exists(f): continue
    lg = L(f); st = [r['step'] for r in lg]; ok = models.get(f'aa_s{s}', {}).get('converged')
    ax[0].plot(st, [r['bob_err'] for r in lg], color='#1f6fb4' if ok else '#b0b0b0', lw=1.2)
    ax[1].plot(st, [r['eve_err'] for r in lg], color='#d0662a' if ok else '#b0b0b0', lw=1.2)
ax[0].set_title("Bob bit error, 10 seeds (grey = not converged)"); ax[1].set_title("Eve bit error, same seeds")
for a in ax: a.set_xlabel('training step'); a.axhline(0.5, ls=':', c='k', lw=.8); a.grid(alpha=.3)
ax[0].set_ylabel('fraction of bits wrong'); fig.tight_layout(); fig.savefig('figs/fig1_training.png', dpi=200); plt.close(fig)
# trade-off as a function of lambda
tags = [t for t in ['aa', 'hard0.25', 'hard1', 'hard4'] if t in conv and conv[t].get('bob')]
if tags:
    lam = {'aa': '0', 'hard0.25': '0.25', 'hard1': '1', 'hard4': '4'}; x = np.arange(len(tags))
    nbk = {'aa': 'anc_aa_1', 'hard0.25': 'anc_hard0.25_1', 'hard1': 'anc_hard1_1', 'hard4': 'anc_hard4_1'}
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    ax[0].plot(x, [conv[t]['bob'][0] for t in tags], 'o-', label='Bob'); ax[0].plot(x, [conv[t]['eve_ph'][0] for t in tags], 's-', label='post-hoc Eve')
    ax[0].set_ylabel('message bits recovered'); ax[0].set_title('(a) confidentiality'); ax[0].axhline(0.5, c='k', ls=':', lw=.8)
    ax[1].plot(x, [conv[t]['next_ctr'][0] for t in tags], 'o-', label='counter i to i+1'); ax[1].plot(x, [conv[t]['key_flip'][0] for t in tags], 's-', label='one key-bit flip')
    ax[1].plot(x, [conv[t]['ctr_flip'][0] for t in tags], '^-', label='one counter-bit flip'); ax[1].axhline(0.5, c='k', ls=':', lw=.8)
    ax[1].text(-0.1, 0.515, 'ideal and AES-128 = 0.50', fontsize=8); ax[1].set_ylim(0, 0.56); ax[1].set_ylabel('output bits changed'); ax[1].set_title('(b) diffusion')
    ax[2].plot(x, [nb[nbk[t]]['mlp_acc'][0] if nbk[t] in nb else np.nan for t in tags], 'o-', label='MLP next-block')
    ax[2].plot(x, [nb[nbk[t]]['copy_prev_acc'] if nbk[t] in nb else np.nan for t in tags], 's-', label='copy previous block')
    ax[2].plot(x, [conv[t]['key_recovery']['32']['future_bit_acc'] for t in tags], '^-', label='gradient key recovery (n=32)')
    ax[2].axhline(0.5, c='k', ls=':', lw=.8); ax[2].set_ylim(0.45, 1.02); ax[2].set_ylabel('future bits predicted'); ax[2].set_title('(c) attacks')
    for a in ax: a.set_xticks(x); a.set_xticklabels([lam[t] for t in tags]); a.set_xlabel('hardening weight λ'); a.grid(alpha=.3)
    ax[0].legend(frameon=False, fontsize=8, loc='upper right'); ax[1].legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(0.0, 0.88)); ax[2].legend(frameon=False, fontsize=8, loc='lower left')
    fig.tight_layout(); fig.savefig('figs/fig3_tradeoff.png', dpi=200); plt.close(fig)
# next-block bar chart
nb = R['nextblock']
order = [('lcg_0', 'LCG-32'), ('MT19937_0', 'MT19937'), ('PCG64_0', 'PCG64'), ('aes_0', 'AES-128-CTR'), ('chacha_0', 'ChaCha20'), ('urandom_0', 'OS urandom'),
         ('deb_1', 'De Bernardi (repr.)'), ('lstm_1', 'LSTM gen. (repr.)'), ('gan_1', 'GAN-PRNG (simpl.)'), ('anc_paper_1', 'ANC, Bob-only ablation'), ('anc_aa_1', 'ANC (Abadi-Andersen)'),
         ('anc_hard0.25_1', 'ANC-H λ=0.25'), ('anc_hard1_1', 'ANC-H λ=1'), ('anc_hard4_1', 'ANC-H λ=4')]
order = [(k, n) for k, n in order if k in nb]
if order:
    fig, ax = plt.subplots(figsize=(10, 3.8)); x = np.arange(len(order))
    best = [max(nb[k]['copy_prev_acc'], nb[k]['mlp_acc'][0], nb[k]['gpt_bit_acc'][0]) for k, _ in order]
    mlp = [nb[k]['mlp_acc'][0] for k, _ in order]; err = [[nb[k]['mlp_acc'][0]-nb[k]['mlp_acc'][1] for k, _ in order], [nb[k]['mlp_acc'][2]-nb[k]['mlp_acc'][0] for k, _ in order]]
    ax.bar(x-0.2, mlp, 0.4, yerr=err, color='#1f6fb4', label='MLP predictor (95% CI)')
    ax.bar(x+0.2, [nb[k]['copy_prev_acc'] for k, _ in order], 0.4, color='#d0662a', label='copy previous block')
    ax.axhline(0.5, c='k', ls=':', lw=.8); ax.set_xticks(x); ax.set_xticklabels([n for _, n in order], rotation=30, ha='right')
    ax.set_ylabel('next-block bit accuracy'); ax.set_ylim(0.45, 1.0); ax.legend(frameon=False); ax.grid(axis='y', alpha=.3)
    fig.tight_layout(); fig.savefig('figs/fig2_nextblock.png', dpi=200); plt.close(fig)
# key recovery figure
KR = R['keyrec']
if KR:
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    grp_ = {'ANC (λ=0)': 'aa', 'ANC-H λ=1': 'hard1', 'ANC-H λ=4': 'hard4'}
    for lab, t in grp_.items():
        runs = [v for k, v in KR.items() if re.match(re.escape(t) + r'_s\d+$', k)]
        if not runs: continue
        ns = sorted({int(n) for r in runs for n in r['scaling']})
        f = [np.mean([r['scaling'][str(n)]['future_bit_acc'] for r in runs if str(n) in r['scaling']]) for n in ns]
        c = [np.mean([r['scaling'][str(n)]['base_copy_last'] for r in runs if str(n) in r['scaling']]) for n in ns]
        l, = ax[0].plot(ns, f, 'o-', label=lab); ax[0].plot(ns, c, '--', color=l.get_color(), alpha=.7)
        ds = sorted(int(d) for d in runs[0]['landscape'])
        ax[1].plot(ds, [np.mean([r['landscape'][str(d)][0] for r in runs]) for d in ds], 'o-', label=lab)
    ax[0].set_xscale('log', base=2); ax[0].set_xlabel('observed output blocks n'); ax[0].set_ylabel('future bits predicted'); ax[0].axhline(0.5, c='k', ls=':', lw=.8)
    ax[0].set_title('(a) gradient key recovery (dashed: copy last block)'); ax[0].legend(frameon=False, fontsize=8)
    ax[1].set_xlabel('Hamming distance from the true key'); ax[1].set_ylabel('observed bits reproduced'); ax[1].axhline(0.5, c='k', ls=':', lw=.8)
    ax[1].set_title('(b) ANC key landscape'); ax[1].legend(frameon=False, fontsize=8)
    if R['deb']:
        d0 = next(iter(R['deb'].values()))['landscape']; ds = sorted(int(d) for d in d0)
        ax[2].plot([max(d, 0.5) for d in ds], [d0[str(d)] for d in ds], 'o-', color='#7a3e9d')
        ax[2].set_xscale('log', base=2); ax[2].set_xlabel('distance from the true seed (0 plotted at 0.5)'); ax[2].set_ylabel('observed bits reproduced')
        ax[2].axhline(0.5, c='k', ls=':', lw=.8); ax[2].set_title('(c) De Bernardi seed landscape')
    for a in ax: a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig('figs/fig4_keyrec.png', dpi=200); plt.close(fig)
print(json.dumps({k: (v if k != 'models' else len(v)) for k, v in R.items()}, indent=0, default=str)[:6000])
