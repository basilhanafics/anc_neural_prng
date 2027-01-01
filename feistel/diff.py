import os as _os; ANC_ROOT = _os.environ.get('ANC_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
"""Differential distinguisher on consecutive counters (the attacker sees outputs for c and c+1 in counter mode).
For each round count r: per-output-bit flip probability p_j = P[out_j(c) != out_j(c+1)] over n counters;
statistic = max_j |p_j - 1/2| and its z-score; ideal (random) => |z| ~ N(0,1) max over 128 bits ~ 3."""
import sys, json, numpy as np, torch; sys.path.insert(0, f'{ANC_ROOT}'); sys.path.insert(0, f'{ANC_ROOT}/feistel')
import fe, anc
torch.set_num_threads(2)
@torch.no_grad()
def trace(F, x, k, rmax, rot=5):
    L = x; R = torch.ones_like(x); K = fe.subkeys(k, rmax); outs = []
    for i in range(rmax):
        f = torch.sign(F(R, K[i])); L, R = R, torch.roll(L*f, rot, dims=1); outs.append(torch.cat([L, R], 1) > 0)
    return outs
def run(kind, seed, rmax=64, n=1 << 17, ks=7, start=12345):
    F = fe.load_F(kind, seed); g = torch.Generator().manual_seed(ks); k = (torch.randint(0, 2, (64,), generator=g).float()*2-1)[None]
    flips = None; ones = None; cnt = 0
    for st in range(0, n, 1 << 14):
        c = np.arange(start+st, start+st+(1 << 14)+1, dtype=np.uint64)
        tr = trace(F, anc.int_to_pm(c), k.expand(len(c), 64), rmax)
        fl = torch.stack([(o[1:] != o[:-1]).float().sum(0) for o in tr]); on = torch.stack([o[:-1].float().sum(0) for o in tr])
        flips = fl if flips is None else flips+fl; ones = on if ones is None else ones+on; cnt += len(c)-1
    p = flips/cnt; q = ones/cnt; se = 0.5/np.sqrt(cnt)
    return {r+1: dict(flip_max_dev=float((p[r]-.5).abs().max()), flip_max_z=float(((p[r]-.5).abs()/se).max()),
                      mean_hd_frac=float(p[r].mean()), mean_hd_z=float((p[r].mean()-.5)/(se/np.sqrt(128))),
                      bias_max_z=float(((q[r]-.5).abs()/se).max())) for r in range(rmax)}
if __name__ == '__main__':
    out = {}
    for kind, seeds in (('trained', (1, 4, 6, 8, 10)), ('untrainedL', (1, 2, 3))):
        for s in seeds:
            res = run(kind, s); out[f'{kind}_s{s}'] = res
            print(kind, s, ' '.join(f"r{r}:z{res[r]['flip_max_z']:.0f}/hd{res[r]['mean_hd_z']:.0f}/b{res[r]['bias_max_z']:.0f}" for r in (16, 24, 32, 40, 48, 56, 64)), flush=True)
    json.dump(out, open('results/feistel/differential.json', 'w'), indent=1)
