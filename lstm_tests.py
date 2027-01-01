"""Tests on the reproduced LSTM (seed, offset) generators: finite-difference recurrences, seed search, next-block attack, basic statistics."""
import sys, json, os, time, numpy as np, torch
from math import comb
from scipy import stats
import lstm_prng as LP, attacks
torch.set_num_threads(1); M = 65536
def fd(w, k):
    c = [(-1)**(j+1)*comb(k, j) for j in range(1, k+1)]
    return sum(c[j-1]*w[k-j:len(w)-j] for j in range(1, k+1)) % M, w[k:]
def recurrences(g, n_seeds=60, span=4096, beyond=False, rng=None):
    rng = rng or np.random.default_rng(0); out = {}; chg = []
    W = []
    for s in rng.integers(0, M, n_seeds):
        o0 = int(rng.integers(2**20, 2**24)) if beyond else int(rng.integers(0, M-span)); W.append(LP.words(g, int(s), np.arange(o0, o0+span)))
    for w in W: chg.append((np.unpackbits(w[1:].astype('>u2').view(np.uint8)) != np.unpackbits(w[:-1].astype('>u2').view(np.uint8))).mean())
    for k in (1, 2, 3, 4, 5):
        tol = 2**(k-1); h = []; hb = []; bit = []
        for w in W:
            p, t = fd(w, k); d = np.minimum((p-t) % M, (t-p) % M)
            h.append((d <= tol).all(1).mean()); hb.append((d <= 64).all(1).mean())
            bit.append((np.unpackbits(p.astype('>u2').view(np.uint8)) == np.unpackbits(t.astype('>u2').view(np.uint8))).mean())
        out[f'order{k}'] = dict(within_rounding=float(np.mean(h)), within_64=float(np.mean(hb)), bit_acc=float(np.mean(bit)))
    out['bits_changed_between_calls'] = float(np.mean(chg)); return out
def brute(g, n=100, rng=np.random.default_rng(1)):
    allS = np.arange(M); ok = 0; t = time.time(); cands = []
    for _ in range(n):
        s = int(rng.integers(0, M)); o = int(rng.integers(0, M)); y = LP.words(g, s, np.array([o]))[0]
        with torch.no_grad():
            Y = g(torch.tensor(allS, dtype=torch.float64), torch.full((M,), float(o), dtype=torch.float64)).numpy()
        Y = np.rint(Y).astype(np.int64) % M; dd = np.minimum((Y-y) % M, (y-Y) % M); c = allS[(dd <= 1).all(1)]   # +-1: batched vs single float rounding
        if len(c) > 1:
            y2 = LP.words(g, s, np.array([o+1]))[0]; c = c[np.array([(np.minimum((LP.words(g, int(x), np.array([o+1]))[0]-y2) % M, (y2-LP.words(g, int(x), np.array([o+1]))[0]) % M) <= 1).all() for x in c])]
        cands.append(len(c)); fut = np.arange(o+2, o+502)
        ok += len(c) > 0 and (LP.words(g, int(c[0]), fut) == LP.words(g, s, fut)).mean() >= 0.999
    return dict(success=ok/n, mean_candidates=float(np.mean(cands)), seconds_per_target=(time.time()-t)/n, n_targets=n)
def basic_stats(g, n_calls=1 << 17):
    w = LP.words(g, 12345, np.arange(n_calls)).astype('>u2'); b = np.unpackbits(w.view(np.uint8))
    z = abs(2*b.mean()-1)*np.sqrt(b.size); by = np.packbits(b)
    return dict(ones=float(b.mean()), monobit_p=float(2*stats.norm.sf(z)), byte_chi2_p=float(stats.chisquare(np.bincount(by, minlength=256)).pvalue))
if __name__ == '__main__':
    sd = int(sys.argv[1]); g = LP.load(sd); r = dict(seed=sd, train_log_last=json.load(open(f'models/lstmgen_s{sd}_log.json'))[-1])
    r['recurrence_16bit'] = recurrences(g); r['recurrence_beyond'] = recurrences(g, beyond=True)
    r['stats'] = basic_stats(g); r['brute_force'] = brute(g)
    r['next_block'] = attacks.next_block_attack(lambda k: LP.Gen(g, k), budget_s=100)
    os.makedirs('results/lstm', exist_ok=True); json.dump(r, open(f'results/lstm/lstm_s{sd}.json', 'w'), indent=1)
    print(sd, 'bits changed', round(r['recurrence_16bit']['bits_changed_between_calls'], 3), {k: (round(v['within_rounding'], 4), round(v['bit_acc'], 4)) for k, v in r['recurrence_16bit'].items() if k.startswith('order')})
    print('   beyond 2^20:', {k: (round(v['within_rounding'], 4), round(v['bit_acc'], 4)) for k, v in r['recurrence_beyond'].items() if k.startswith('order')})
    print('   stats', r['stats'], 'brute', r['brute_force'], 'nb mlp', r['next_block']['mlp_acc'], 'copy', r['next_block']['copy_prev_acc'])
