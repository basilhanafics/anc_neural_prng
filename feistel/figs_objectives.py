import json, glob, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'serif', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
BLUE, ORANGE, AQUA, GREY, INK = '#257de0', '#f47230', '#00b894', '#9c9c9c', '#333333'
FAM = {'R': AQUA, 'D': AQUA, 'A': ORANGE, 'AD': ORANGE, 'AS': ORANGE, 'G': BLUE, 'P': BLUE, 'PD': BLUE}
NAME = {'R': 'Un-\ntrained', 'D': 'Design\nonly', 'G': 'Disc.\nGAN', 'P': 'Pred.\nGAN', 'PD': 'Pred.\nGAN +\ndesign', 'A': 'ANC', 'AD': 'ANC +\ndesign', 'AS': 'ANC\n(GAN\noptim.)'}
def runs(tag):
    out = []
    for f in sorted(glob.glob(f'results/feistel/rounds_{tag}_s*.json')):
        d = json.load(open(f)); rmax = max(int(k) for k in d['per_round']); s = d['seed']
        rf = json.load(open(f'results/feistel/rf_{tag}_s{s}.json'))
        r = d['rounds_to_pass']; out.append((r if r is not None else rmax + 1, r is None, rf['single_round']['sac_R_mean']))
    return out
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.3), gridspec_kw={'width_ratios': [8, 6]})
rng = np.random.default_rng(0)
for a, arch, order in ((ax[0], '', ['PD', 'G', 'D', 'P', 'R', 'AD', 'A', 'AS']), (ax[1], '_tanh512', ['G', 'D', 'R', 'AD', 'P', 'A'])):
    for i, m in enumerate(order):
        L = runs(m + arch)
        if not L: continue
        y = np.array([r[0] for r in L]); cen = np.array([r[1] for r in L]); x = i + rng.uniform(-.16, .16, len(y))
        a.scatter(x[~cen], y[~cen], s=22, color=FAM[m], edgecolor='white', linewidth=.8, zorder=3)
        if cen.any(): a.scatter(x[cen], y[cen], s=30, marker='^', color=FAM[m], edgecolor='white', linewidth=.8, zorder=3)
        a.hlines(np.median(y), i - .3, i + .3, color=INK, lw=1.6, zorder=4)
    a.set_xticks(range(len(order))); a.set_xticklabels([NAME[m] for m in order], fontsize=7.5)
    a.set_ylim(0, 108); a.grid(axis='y', color='#e5e5e5', lw=.6); a.set_axisbelow(True)
ax[0].set_ylabel('Feistel rounds needed to pass'); ax[0].set_title('(a) ReLU network, 128-256-256-64', fontsize=9)
ax[1].set_title('(b) tanh network, 128-512-512-64', fontsize=9)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker='o', ls='', color=c, label=l) for c, l in ((AQUA, 'no adversary'), (BLUE, 'GAN objective'), (ORANGE, 'ANC objective'))] + [Line2D([], [], color=INK, lw=1.6, label='median'), Line2D([], [], marker='^', ls='', color=GREY, label='not passed by round 100')]
fig.legend(handles=h, loc='lower center', ncol=5, frameon=False, fontsize=7.5, bbox_to_anchor=(.5, -.02))
fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig('figs/fig5_objectives.png', dpi=220); plt.close(fig)
# figure 6: dose response and mechanism
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
ws = ['0', '0.5', '1', '2', '4']; med = []
for i, w in enumerate(ws):
    L = runs(f'DW_w{w}'); y = [r[0] for r in L]; med.append(np.median(y))
    ax[0].scatter(i + rng.uniform(-.1, .1, len(y)), y, s=22, color=ORANGE, edgecolor='white', linewidth=.8, zorder=3)
D = [r[0] for r in runs('D')]
ax[0].plot(range(len(ws)), med, color=INK, lw=1.4, zorder=2)
ax[0].axhline(np.median(D), color=AQUA, lw=1.2, ls='--'); ax[0].text(4.2, np.median(D) - 11, 'design only (no Bob, no Eve)', fontsize=7, ha='right', color=INK)
ax[0].set_xticks(range(len(ws))); ax[0].set_xticklabels(ws); ax[0].set_xlabel("weight of Bob's loss (Eve term kept)"); ax[0].set_ylabel('Feistel rounds needed to pass')
ax[0].set_ylim(0, 90); ax[0].set_title('(a) dose response', fontsize=9); ax[0].grid(axis='y', color='#e5e5e5', lw=.6); ax[0].set_axisbelow(True)
for arch, mk in (('', 'o'), ('_tanh512', 's')):
    for m in FAM:
        L = runs(m + arch)
        if L: ax[1].scatter([r[2] for r in L], [r[0] for r in L], s=18, marker=mk, color=FAM[m], edgecolor='white', linewidth=.6, zorder=3)
for w in ws:
    L = runs(f'DW_w{w}'); ax[1].scatter([r[2] for r in L], [r[0] for r in L], s=18, color=ORANGE, edgecolor='white', linewidth=.6, zorder=3)
ax[1].set_xlabel('single-round diffusion (fraction of bits flipped)'); ax[1].set_ylabel('Feistel rounds needed to pass')
ax[1].set_title('(b) diffusion predicts rounds', fontsize=9); ax[1].grid(color='#e5e5e5', lw=.6); ax[1].set_axisbelow(True)
h = [Line2D([], [], marker='o', ls='', color=c, label=l) for c, l in ((AQUA, 'no adversary'), (BLUE, 'GAN'), (ORANGE, 'ANC'))] + [Line2D([], [], marker='s', ls='', color=GREY, label='tanh network')]
ax[1].legend(handles=h, frameon=False, fontsize=7, loc='upper right')
fig.tight_layout(); fig.savefig('figs/fig6_mechanism.png', dpi=220); plt.close(fig)
print('ok')
