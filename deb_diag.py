"""Is De Bernardi next-block predictability within a call (two halves of one 128-bit output) or across calls?"""
import numpy as np, torch, torch.nn as nn, debernardi as D, attacks
torch.set_num_threads(2); torch.manual_seed(0)
npg = D.NPGen(D.load(1)); rng = np.random.default_rng(0)
def data(keys, per=600):
    X = []
    for k in keys:
        g = D.DebGen(1, k, npg); st = 2*int(rng.integers(0, 2**20))   # aligned to call boundary
        X.append(g.blocks(st, per*6).reshape(per, 6, 64))              # 3 consecutive calls = 6 blocks
    return np.concatenate(X).astype(np.float32)
tr, te = data(range(256)), data(range(10**6, 10**6+64))
def fit(xi, yi, name):
    xtr = torch.tensor(tr[:, xi].reshape(len(tr), -1)*2-1); ytr = torch.tensor(tr[:, yi])
    xte = torch.tensor(te[:, xi].reshape(len(te), -1)*2-1); yte = torch.tensor(te[:, yi])
    m = attacks.MLP(len(xi)); o = torch.optim.Adam(m.parameters(), 1e-3)
    for ep in range(4):
        p = torch.randperm(len(xtr))
        for i in range(0, len(xtr), 256):
            b = p[i:i+256]; l = nn.functional.binary_cross_entropy_with_logits(m(xtr[b]), ytr[b]); o.zero_grad(); l.backward(); o.step()
    with torch.no_grad(): a = ((m(xte) > 0).float() == yte).float().mean().item()
    print(f'{name:60s} {a:.4f}', flush=True)
fit([0, 1, 2, 3], 4, 'cross-call: blocks of 2 previous calls -> first half of next call')
fit([4], 5, 'within-call: first half -> second half of the same call')
fit([0, 1, 2, 3, 4], 5, 'both: 2 previous calls + first half -> second half')
fit([1], 2, 'cross-call, one block: second half of call -> first half of next call')
