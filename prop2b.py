import numpy as np, torch, torch.nn as nn, json, debernardi as D
M = 65536
def make_net(width=30, depth=4, act='leaky', seed=0):
    torch.manual_seed(seed); L = []; d = 2
    A = {'leaky': nn.LeakyReLU(), 'tanh': nn.Tanh(), 'sigmoid': nn.Sigmoid()}[act]
    for _ in range(depth): L += [nn.Linear(d, width), A]; d = width
    return nn.Sequential(*L, nn.Linear(d, 8)).double()
def words(f, seed, off, in_scale=1.0, gain=1.0):
    with torch.no_grad():
        x = torch.tensor(np.stack([np.full(len(off), float(seed)), off.astype(np.float64)], 1))*in_scale
        y = torch.remainder(f(x)*gain, M).numpy()
    return np.rint(y).astype(np.int64) % M
def diffpred(w, k):   # predict w[t] from k previous values with the k-th order finite-difference rule
    c = [(-1)**(j+1)*int(np.math.comb(k, j)) for j in range(1, k+1)] if hasattr(np, 'math') else None
    from math import comb
    c = [(-1)**(j+1)*comb(k, j) for j in range(1, k+1)]
    p = sum(c[j-1]*w[k-j:len(w)-j] for j in range(1, k+1)) % M
    return p, w[k:]
def check(wfun, n_seeds=60, span=4096, rng=np.random.default_rng(0), beyond=False):
    out = {}
    for k in (2, 3):
        hit = []; bit = []; chg = []
        for s in rng.integers(0, M, n_seeds):
            o0 = int(rng.integers(2**20, 2**24)) if beyond else int(rng.integers(0, M-span)); w = wfun(int(s), np.arange(o0, o0+span))
            p, t = diffpred(w, k); d = np.minimum((p-t) % M, (t-p) % M)
            hit.append((d <= 1).all(1).mean())
            bit.append((np.unpackbits(p.astype('>u2').view(np.uint8)) == np.unpackbits(t.astype('>u2').view(np.uint8))).mean())
            chg.append((np.unpackbits(w[1:].astype('>u2').view(np.uint8)) != np.unpackbits(w[:-1].astype('>u2').view(np.uint8))).mean())
        out[f'order{k}'] = dict(holds=float(np.mean(hit)), bit_acc=float(np.mean(bit)))
        out['bits_changed_between_calls'] = float(np.mean(chg))
    return out
R = {}
g = D.load(1).double(); f = lambda x: g.o(g.h(x))
R['De Bernardi trained, 16-bit offsets'] = check(lambda s, o: words(f, s, o))
R['De Bernardi trained, offsets 2^20..2^24'] = check(lambda s, o: words(f, s, o), beyond=True)
for act in ('leaky', 'tanh', 'sigmoid'):
    for gain in (2.0**20, 2.0**26):
        rs = [check(lambda s, o, n=make_net(act=act, seed=i): words(n, s, o, 1/M, gain), n_seeds=30) for i in range(5)]
        R[f'untrained 4x30 {act}, inputs/2^16, output x2^{int(np.log2(gain))}'] = {k: ({kk: float(np.mean([r[k][kk] for r in rs])) for kk in rs[0][k]} if isinstance(rs[0][k], dict) else float(np.mean([r[k] for r in rs]))) for k in rs[0]}
json.dump(R, open('results/prop2.json', 'w'), indent=1)
for k, v in R.items():
    print(f"{k:52s} bits changed {v['bits_changed_between_calls']:.3f} | order-2 holds {v['order2']['holds']:.4f} bit acc {v['order2']['bit_acc']:.4f} | order-3 holds {v['order3']['holds']:.4f} bit acc {v['order3']['bit_acc']:.4f}")
