"""Do the conclusions depend on using the sign of each output? Four extraction rules:
 sign | debiased sign (per-position median threshold) | 2-bit quantile code | 8-bit CDF code (as in the earlier manuscript)."""
import sys, json, os, time, numpy as np, torch, torch.nn as nn, anc
from scipy import stats
torch.set_num_threads(1)
@torch.no_grad()
def raw(A, key, c0, n):
    x = anc.int_to_pm(np.arange(c0, c0+n, dtype=np.uint64)); return A(x, key.expand(n, 64)).numpy()
def make_extractors(A):
    g = torch.Generator().manual_seed(5)
    with torch.no_grad(): cal = A(anc.rbits(20000), anc.rbits(20000)).numpy()          # calibration on random keys/inputs
    med = np.median(cal, 0); q = np.quantile(cal, [0.25, 0.5, 0.75], axis=0); s = np.sort(cal.ravel())
    def sign(y): return (y > 0).astype(np.uint8)
    def debiased(y): return (y > med).astype(np.uint8)
    def q2(y):
        lv = (y > q[0]).astype(int) + (y > q[1]) + (y > q[2]); return np.stack([(lv >> 1) & 1, lv & 1], -1).reshape(len(y), -1).astype(np.uint8)
    def cdf8(y):
        b = (np.searchsorted(s, y.ravel())/len(s)*255.999).astype(np.uint8); return np.unpackbits(b).reshape(len(y), -1)
    return dict(sign=sign, debiased_sign=debiased, quantile_2bit=q2, cdf_8bit=cdf8)
def stat_tests(bits):
    x = bits.ravel(); z = abs(2*x.mean()-1)*np.sqrt(x.size); by = np.packbits(x)
    return dict(ones=float(x.mean()), monobit_p=float(2*stats.norm.sf(z)), byte_chi2_p=float(stats.chisquare(np.bincount(by, minlength=256)).pvalue))
def next_call_attack(A, ex, n_train=128, n_test=32, per=600, seed=0):
    rng = np.random.default_rng(seed); g = torch.Generator().manual_seed(seed)
    def data(nk):
        X = []
        for _ in range(nk):
            k = torch.randint(0, 2, (1, 64), generator=g).float()*2-1; c0 = int(rng.integers(0, 2**40))
            X.append(ex(raw(A, k, c0, per*3)).reshape(per, 3, -1))
        return np.concatenate(X).astype(np.float32)
    tr, te = data(n_train), data(n_test); W = tr.shape[2]
    m = nn.Sequential(nn.Linear(2*W, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, W)); o = torch.optim.Adam(m.parameters(), 1e-3)
    xtr = torch.tensor(tr[:, :2].reshape(len(tr), -1)*2-1); ytr = torch.tensor(tr[:, 2]); t0 = time.time()
    for ep in range(4):
        p = torch.randperm(len(xtr))
        for i in range(0, len(xtr), 256):
            b = p[i:i+256]; l = nn.functional.binary_cross_entropy_with_logits(m(xtr[b]), ytr[b]); o.zero_grad(); l.backward(); o.step()
        if time.time()-t0 > 90: break
    with torch.no_grad(): acc = float(((m(torch.tensor(te[:, :2].reshape(len(te), -1)*2-1)) > 0).float() == torch.tensor(te[:, 2])).float().mean())
    copy = float((te[:, 2] == te[:, 1]).mean())
    return dict(bits_per_call=W, mlp_next_call_acc=acc, copy_prev_acc=copy)
if __name__ == '__main__':
    tag, sd = sys.argv[1], int(sys.argv[2]); A = anc.load(tag, sd)[0]; exs = make_extractors(A); out = {}
    key = torch.randint(0, 2, (1, 64), generator=torch.Generator().manual_seed(7)).float()*2-1
    y = raw(A, key, 0, 1 << 17)
    for name, ex in exs.items():
        out[name] = {**stat_tests(ex(y)), **next_call_attack(A, ex)}
        print(tag, sd, name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[name].items()}, flush=True)
    os.makedirs('results/extraction', exist_ok=True); json.dump(out, open(f'results/extraction/{tag}_s{sd}.json', 'w'), indent=1)
