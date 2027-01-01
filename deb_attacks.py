"""Attacks on the reproduced De Bernardi predictive-GAN PRNG. usage: python deb_attacks.py MODEL_SEED"""
import sys, json, os, time, numpy as np, torch, debernardi as D, attacks
torch.set_num_threads(1)
M = 65536
def bits_of(w): return np.unpackbits(w.astype('>u2').view(np.uint8))
def brute_force(npg, n_targets=200, seed=0):
    """observe one 128-bit call at a known offset, enumerate all 2^16 seeds"""
    rng = np.random.default_rng(seed); allS = np.arange(M); res = []; t = time.time()
    for _ in range(n_targets):
        s_true = int(rng.integers(0, M)); o = int(rng.integers(0, M))
        y = npg.words(s_true, np.array([o]))[0]
        cand = allS[(npg.words(allS, np.full(M, o)) == y).all(1)]
        if len(cand) > 1:   # disambiguate with the next call
            y2 = npg.words(s_true, np.array([o+1]))[0]; cand = cand[(npg.words(cand, np.full(len(cand), o+1)) == y2).all(1)]
        s_hat = int(cand[0]); fut = np.arange(o+2, o+1002)
        pred = (npg.words(s_hat, fut) == npg.words(s_true, fut)).mean()
        res.append(dict(n_cand=int(len(cand)), true_in=bool(s_true in cand), future_word_acc=float(pred)))
    return dict(success=float(np.mean([r['future_word_acc'] == 1.0 for r in res])), mean_candidates=float(np.mean([r['n_cand'] for r in res])),
                seconds_per_target=(time.time()-t)/n_targets, n_targets=n_targets)
def gradient(g, n_targets=50, restarts=32, steps=500, seed=0, n_obs=8):
    """gradient descent on a real-valued seed through the network (circular distance loss on the modulo outputs)"""
    rng = np.random.default_rng(seed); ok = 0; dist = []
    for p in g.parameters(): p.requires_grad_(False)
    for _ in range(n_targets):
        s_true = int(rng.integers(0, M)); o = torch.arange(int(rng.integers(0, M-100)), 0, -1)[:n_obs].flip(0).float()
        with torch.no_grad(): y = torch.round(g(torch.full((n_obs,), float(s_true)), o))
        s = (torch.rand(restarts)*M).requires_grad_(True); opt = torch.optim.Adam([s], 64.0)
        for _ in range(steps):
            out = g(s.repeat_interleave(n_obs), o.repeat(restarts)).reshape(restarts, n_obs, 8)
            d = torch.remainder(out - y + M/2, M) - M/2; l = d.abs().mean((1, 2)); opt.zero_grad(); l.sum().backward(); opt.step()
            with torch.no_grad(): s.clamp_(0, M-1)
        with torch.no_grad():
            cand = torch.round(s); best = cand[l.argmin()].item(); dist.append(abs(best - s_true)); ok += best == s_true
    return dict(success=ok/n_targets, median_seed_error=float(np.median(dist)), n_targets=n_targets)
def landscape(npg, n_targets=50, seed=0, n_obs=16):
    """fraction of output bits matched by seeds at distance d from the true seed"""
    rng = np.random.default_rng(seed); ds = [0, 1, 2, 4, 16, 256, 4096, 32768]; out = {d: [] for d in ds}
    for _ in range(n_targets):
        s = int(rng.integers(0, M)); o = np.arange(int(rng.integers(0, M-n_obs)), 0, -1)[:n_obs][::-1]
        y = bits_of(npg.words(s, o))
        for d in ds: out[d].append((bits_of(npg.words((s+d) % M, o)) == y).mean())
    return {str(d): float(np.mean(v)) for d, v in out.items()}
if __name__ == '__main__':
    ms = int(sys.argv[1]); g = D.load(ms); npg = D.NPGen(g)
    r = dict(model_seed=ms, train_log_last=json.load(open(f'models/deb_s{ms}_log.json'))[-1])
    r['brute_force'] = brute_force(npg); print('bf', r['brute_force'], flush=True)
    r['landscape'] = landscape(npg); print('ls', r['landscape'], flush=True)
    r['gradient'] = gradient(g); print('grad', r['gradient'], flush=True)
    t = time.time(); npg.words(7, np.arange(1 << 20)); r['throughput_mbit_s_numpy'] = (1 << 20)*128/(time.time()-t)/1e6
    r['period_bits_16bit_offset'] = 65536*128
    r['next_block'] = attacks.next_block_attack(lambda k: D.DebGen(ms, k, npg), budget_s=100); print('nb', r['next_block'], flush=True)
    os.makedirs('results/deb', exist_ok=True); json.dump(r, open(f'results/deb/deb_s{ms}.json', 'w'), indent=1)
