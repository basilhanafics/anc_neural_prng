"""Proposition 2 check: a piecewise-linear network fed (seed, offset) with a modulo output satisfies
w(o+1) = 2 w(o) - w(o-1) (mod 2^16) except at linear-region boundaries along the offset line."""
import numpy as np, torch, torch.nn as nn, json, debernardi as D
M = 65536
def make_net(width=30, depth=4, act='leaky', seed=0):
    torch.manual_seed(seed); L = []; d = 2
    A = {'leaky': nn.LeakyReLU(), 'relu': nn.ReLU(), 'tanh': nn.Tanh(), 'sigmoid': nn.Sigmoid()}[act]
    for _ in range(depth): L += [nn.Linear(d, width), A]; d = width
    return nn.Sequential(*L, nn.Linear(d, 8)).double()
def words_torch(net, seed, off):
    with torch.no_grad():
        x = torch.tensor(np.stack([np.full(len(off), float(seed)), off.astype(np.float64)], 1))
        y = torch.remainder(net(x), M).numpy()
    return (np.rint(y).astype(np.int64) % M)
def check(wfun, n_seeds=100, span=4096, beyond=False, rng=np.random.default_rng(0)):
    hit = []; breaks = []; bitacc = []
    for s in rng.integers(0, M, n_seeds):
        o0 = int(rng.integers(2**20, 2**24)) if beyond else int(rng.integers(0, M-span))
        o = np.arange(o0, o0+span); w = wfun(int(s), o)
        pred = (2*w[1:-1]-w[:-2]) % M; d = np.minimum((pred-w[2:]) % M, (w[2:]-pred) % M)
        ok = (d <= 1).all(1); hit.append(ok.mean()); breaks.append((~ok).sum()/span*M)
        # closed-form bit predictor: predict next call's 128 bits from the previous two calls
        pb = np.unpackbits(pred.astype('>u2').view(np.uint8)); tb = np.unpackbits(w[2:].astype('>u2').view(np.uint8))
        bitacc.append((pb == tb).mean())
    return dict(recurrence_holds=float(np.mean(hit)), breaks_per_65536_offsets=float(np.mean(breaks)), closed_form_bit_acc=float(np.mean(bitacc)))
R = {}
g = D.load(1).double()
R['De Bernardi trained (16-bit offsets)'] = check(lambda s, o: words_torch(lambda x: g.o(g.h(x)), s, o))
R['De Bernardi trained (offsets 2^20 to 2^24)'] = check(lambda s, o: words_torch(lambda x: g.o(g.h(x)), s, o), beyond=True)
for name, kw in [('untrained, 4x30 leaky ReLU (paper architecture)', {}), ('untrained, 4x30 ReLU', dict(act='relu')),
                 ('untrained, 2x30 leaky ReLU', dict(depth=2)), ('untrained, 8x128 leaky ReLU', dict(depth=8, width=128)),
                 ('untrained, 4x30 tanh (smooth, contrast)', dict(act='tanh')), ('untrained, 4x30 sigmoid (smooth, contrast)', dict(act='sigmoid'))]:
    rs = [check(lambda s, o, n=make_net(seed=i, **kw): words_torch(n, s, o), n_seeds=40) for i in range(5)]
    R[name + ', 5 inits'] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
json.dump(R, open('results/prop2.json', 'w'), indent=1)
for k, v in R.items(): print(f"{k:55s} holds {v['recurrence_holds']:.4f}  breaks/65536 {v['breaks_per_65536_offsets']:8.1f}  closed-form bit acc {v['closed_form_bit_acc']:.4f}")
