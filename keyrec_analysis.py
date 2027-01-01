"""Key recovery as a function of observed blocks, and the shape of the key landscape.
usage: python keyrec_analysis.py TAG SEED"""
import sys, json, os, torch, numpy as np, anc, attacks
torch.set_num_threads(1)
@torch.no_grad()
def landscape(A, n_targets=20, n_obs=32, dists=(0, 1, 2, 4, 8, 16, 24, 32, 48, 64), per_d=20, seed=0):
    """fraction of observed output bits reproduced by keys at Hamming distance d from the true key"""
    g = torch.Generator().manual_seed(seed); rng = np.random.default_rng(seed); out = {d: [] for d in dists}
    for t in range(n_targets):
        k = torch.randint(0, 2, (1, 64), generator=g).float()*2-1; c0 = int(rng.integers(0, 2**40))
        X = anc.int_to_pm(np.arange(c0, c0+n_obs, dtype=np.uint64)); Y = torch.sign(A(X, k.expand(n_obs, 64)))
        for d in dists:
            K = k.repeat(per_d, 1)
            for r in range(per_d):
                idx = torch.randperm(64, generator=g)[:d]; K[r, idx] *= -1
            fit = (torch.sign(A(X.repeat(per_d, 1), K.repeat_interleave(n_obs, 0))).reshape(per_d, n_obs, 64) == Y).float().mean((1, 2))
            out[d].append(float(fit.mean()))
    return {str(d): [float(np.mean(v)), float(np.std(v))] for d, v in out.items()}
if __name__ == '__main__':
    tag, sd = sys.argv[1], int(sys.argv[2]); A, _, _ = anc.load(tag, sd)
    r = dict(tag=tag, seed=sd, landscape=landscape(A))
    kr = attacks.key_recovery(A, n_targets=10, n_obs=(1, 2, 8, 16, 64))
    old = json.load(open(f'results/model/{tag}_s{sd}.json')).get('key_recovery', {}) if os.path.exists(f'results/model/{tag}_s{sd}.json') else {}
    kr.update({int(k): v for k, v in old.items()})
    r['scaling'] = {str(n): {m: float(np.mean(v)) for m, v in d.items()} for n, d in sorted(kr.items(), key=lambda x: int(x[0]))}
    os.makedirs('results/keyrec', exist_ok=True); json.dump(r, open(f'results/keyrec/{tag}_s{sd}.json', 'w'), indent=1)
    print(tag, sd, json.dumps(r['landscape']), {n: round(v['future_bit_acc'], 3) for n, v in r['scaling'].items()})
