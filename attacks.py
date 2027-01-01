"""Attacks on keyed 64-bit-block generators.
 1. learned next-block prediction (MLP and byte-level Transformer), trained across many keys, tested on unseen keys
 2. white-box gradient key recovery for differentiable (neural) generators
 3. post-hoc Eve: a fresh, larger Eve trained against the frozen Alice
 4. diffusion / avalanche / bias measurements"""
import torch, torch.nn as nn, numpy as np, math, time, json
import anc, gens
N = 64
torch.set_num_threads(1)
# ---------------- data for next-block prediction ----------------
def windows(make_gen, n_keys, per_key, L=5, rng=None, key_offset=0):
    """returns (n_keys*per_key, L, 64) bit windows of L consecutive blocks at random positions, and key ids"""
    X = []; ids = []
    for k in range(n_keys):
        g = make_gen(key_offset + k)
        if isinstance(g, (gens.NPGen,)):   # sequential: take one long run, cut windows
            run = g.blocks(0, per_key*L); X.append(run.reshape(per_key, L, N))
        else:
            for j in range(per_key):
                st = int(rng.integers(0, 2**40)); X.append(g.blocks(st, L)[None])
        ids += [k]*per_key
    return np.concatenate(X).astype(np.uint8), np.array(ids)
def windows_fast(make_gen, n_keys, per_key, L=5, rng=None, key_offset=0):
    """same, but contiguous chunk per key at a random start (fast for counter-mode generators)"""
    X = []; ids = []
    for k in range(n_keys):
        g = make_gen(key_offset + k); st = 0 if isinstance(g, gens.NPGen) else int(rng.integers(0, 2**40))
        X.append(g.blocks(st, per_key*L).reshape(per_key, L, N)); ids += [k]*per_key
    return np.concatenate(X).astype(np.uint8), np.array(ids)
class MLP(nn.Module):
    def __init__(s, ctx): super().__init__(); s.m = nn.Sequential(nn.Linear(ctx*N, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, N))
    def forward(s, x): return s.m(x)
class ByteGPT(nn.Module):
    def __init__(s, T, d=128, L=2, h=4):
        super().__init__(); s.emb = nn.Embedding(256, d); s.pos = nn.Parameter(torch.zeros(T, d))
        layer = nn.TransformerEncoderLayer(d, h, 4*d, 0.0, batch_first=True, norm_first=True)
        s.tr = nn.TransformerEncoder(layer, L); s.out = nn.Linear(d, 256)
        s.register_buffer('mask', torch.triu(torch.full((T, T), float('-inf')), 1))
    def forward(s, t): x = s.emb(t) + s.pos[:t.shape[1]]; return s.out(s.tr(x, mask=s.mask[:t.shape[1], :t.shape[1]]))
def boot_ci(per_key_vals, B=2000, rng=np.random.default_rng(0)):
    v = np.asarray(per_key_vals); m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
def next_block_attack(make_gen, n_train=256, n_test=64, per_key=600, ctx=4, epochs=4, seed=0, budget_s=240):
    """Train MLP and byte-Transformer to predict block ctx+1 from ctx previous blocks; test on unseen keys."""
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    Xtr, _ = windows_fast(make_gen, n_train, per_key, ctx+1, rng, 0)
    Xte, ite = windows_fast(make_gen, n_test, per_key, ctx+1, rng, 10**6)
    res = {}
    # baselines needing no training
    cp = (Xte[:, -1] == Xte[:, -2]).mean(1)      # copy previous block, per window
    pk = [cp[ite == k].mean() for k in range(n_test)]; c = boot_ci(pk); res['copy_prev_acc'] = max(c[0], 1-c[0])
    # MLP
    xtr = torch.tensor(Xtr[:, :ctx].reshape(len(Xtr), -1)*2-1.0).float(); ytr = torch.tensor(Xtr[:, ctx]*1.0).float()
    xte = torch.tensor(Xte[:, :ctx].reshape(len(Xte), -1)*2-1.0).float(); yte = torch.tensor(Xte[:, ctx]*1.0).float()
    m = MLP(ctx); o = torch.optim.Adam(m.parameters(), 1e-3); t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), 256):
            b = perm[i:i+256]; l = nn.functional.binary_cross_entropy_with_logits(m(xtr[b]), ytr[b]); o.zero_grad(); l.backward(); o.step()
        if time.time()-t0 > budget_s: break
    with torch.no_grad():
        lo = m(xte); acc = ((lo > 0).float() == yte).float().mean(1).numpy()
        bce = nn.functional.binary_cross_entropy_with_logits(lo, yte, reduction='none').mean(1).numpy()/math.log(2)
    res['mlp_acc'] = boot_ci([acc[ite == k].mean() for k in range(n_test)])
    res['mlp_bits_per_bit'] = boot_ci([bce[ite == k].mean() for k in range(n_test)])   # 1.0 = no information
    # byte Transformer: tokens = bytes of ctx+1 blocks, loss on final block's 8 bytes
    T = 8*(ctx+1); btr = torch.tensor(np.packbits(Xtr.reshape(len(Xtr), -1), axis=1).astype(np.int64))
    bte = torch.tensor(np.packbits(Xte.reshape(len(Xte), -1), axis=1).astype(np.int64))
    g = ByteGPT(T); o = torch.optim.AdamW(g.parameters(), 3e-4); t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(len(btr))
        for i in range(0, len(btr), 128):
            b = btr[perm[i:i+128]]; lo = g(b[:, :-1])
            l = nn.functional.cross_entropy(lo.reshape(-1, 256), b[:, 1:].reshape(-1)); o.zero_grad(); l.backward(); o.step()
            if time.time()-t0 > budget_s: break
        if time.time()-t0 > budget_s: break
    with torch.no_grad():
        ce = []; bacc = []
        for i in range(0, len(bte), 2048):
            b = bte[i:i+2048]; lo = g(b[:, :-1])[:, -8:]; tgt = b[:, -8:]
            ce.append(nn.functional.cross_entropy(lo.reshape(-1, 256), tgt.reshape(-1), reduction='none').reshape(-1, 8).mean(1).numpy()/math.log(2))
            pred = lo.argmax(-1).numpy().astype(np.uint8); tb = tgt.numpy().astype(np.uint8)
            bacc.append((np.unpackbits(pred, axis=1) == np.unpackbits(tb, axis=1)).mean(1))
        ce = np.concatenate(ce); bacc = np.concatenate(bacc)
    res['gpt_bits_per_byte'] = boot_ci([ce[ite == k].mean() for k in range(n_test)])   # 8.0 = no information
    res['gpt_bit_acc'] = boot_ci([bacc[ite == k].mean() for k in range(n_test)])
    res['gpt_train_s'] = round(time.time()-t0)
    return res
# ---------------- white-box gradient key recovery ----------------
def key_recovery(A, n_targets=10, n_obs=(4, 32), restarts=32, steps=600, lr=0.05, seed=0, future=2000):
    """For each target key: observe n_obs output blocks (sign bits) at known counters; optimise a relaxed key by
    gradient descent through Alice (weights known, Kerckhoffs); score recovered key on unseen future counters."""
    g = torch.Generator().manual_seed(seed); rng = np.random.default_rng(seed); out = {}
    A = A.eval()
    for p in A.parameters(): p.requires_grad_(False)
    for n in n_obs:
        keys = torch.randint(0, 2, (n_targets, N), generator=g).float()*2-1
        c0 = rng.integers(0, 2**40, n_targets)
        X = torch.stack([anc.int_to_pm(np.arange(c, c+n, dtype=np.uint64)) for c in c0])          # T,n,64
        with torch.no_grad(): Y = torch.sign(A(X.reshape(-1, N), keys.repeat_interleave(n, 0))).reshape(n_targets, n, N)
        z = (torch.randn(n_targets, restarts, N, generator=g)*0.1).requires_grad_(True); o = torch.optim.Adam([z], lr)
        Xr = X[:, None].expand(n_targets, restarts, n, N).reshape(-1, N); Yr = Y[:, None].expand(n_targets, restarts, n, N)
        for it in range(steps):
            k = torch.tanh(z)[:, :, None].expand(n_targets, restarts, n, N).reshape(-1, N)
            pred = A(Xr, k).reshape(n_targets, restarts, n, N)
            loss = torch.relu(0.5 - Yr*pred).mean((2, 3)); o.zero_grad(); loss.sum().backward(); o.step()
        with torch.no_grad():
            kh = torch.sign(torch.tanh(z)); kh[kh == 0] = 1
            fit = (torch.sign(A(Xr, kh[:, :, None].expand(n_targets, restarts, n, N).reshape(-1, N))).reshape(n_targets, restarts, n, N) == Yr).float().mean((2, 3))
            best = fit.argmax(1); kb = kh[torch.arange(n_targets), best].clone()
            # greedy bit-flip refinement (local search on the observed-output fit), two passes
            def fitk(kk): return (torch.sign(A(X.reshape(-1, N), kk.repeat_interleave(n, 0))).reshape(n_targets, n, N) == Y).float().mean((1, 2))
            cur = fitk(kb)
            for _ in range(2):
                for j in range(N):
                    k2 = kb.clone(); k2[:, j] *= -1; f2 = fitk(k2); better = f2 > cur
                    kb[better] = k2[better]; cur = torch.where(better, f2, cur)
            keyacc = (kb == keys).float().mean(1)
            cf = rng.integers(2**41, 2**42, n_targets)
            Xf = torch.stack([anc.int_to_pm(np.arange(c, c+future, dtype=np.uint64)) for c in cf]).reshape(-1, N)
            yt = torch.sign(A(Xf, keys.repeat_interleave(future, 0))); yh = torch.sign(A(Xf, kb.repeat_interleave(future, 0)))
            facc = (yt == yh).float().reshape(n_targets, future, N).mean((1, 2))
            yt3 = yt.reshape(n_targets, future, N)
            copy = (yt3 == Y[:, -1:, :]).float().mean((1, 2))                       # baseline: repeat last observed block
            maj = torch.sign(Y.sum(1, keepdim=True)); maj[maj == 0] = 1
            majacc = (yt3 == maj).float().mean((1, 2))                                # baseline: per-bit majority of observed blocks
            kr = torch.randint(0, 2, (n_targets, N), generator=g).float()*2-1
            rnd = (yt == torch.sign(A(Xf, kr.repeat_interleave(future, 0)))).float().reshape(n_targets, future, N).mean((1, 2))
        out[n] = dict(key_bit_acc=keyacc.tolist(), future_bit_acc=facc.tolist(), obs_fit=cur.tolist(),
                      base_copy_last=copy.tolist(), base_majority=majacc.tolist(), base_random_key=rnd.tolist())
    return out
# ---------------- post-hoc Eve ----------------
def posthoc_eve(A, steps=4000, bs=256, seed=0, noise=0.05):
    torch.manual_seed(seed)
    E = nn.Sequential(nn.Linear(N, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, N)); o = torch.optim.Adam(E.parameters(), 1e-3)
    for p in A.parameters(): p.requires_grad_(False)
    for it in range(steps):
        m, k = anc.rbits(bs), anc.rbits(bs)
        with torch.no_grad(): c = A(m, k) + noise*torch.randn(bs, N)
        l = nn.functional.binary_cross_entropy_with_logits(E(c), (m > 0).float()); o.zero_grad(); l.backward(); o.step()
    with torch.no_grad():
        m, k = anc.rbits(20000), anc.rbits(20000); c = A(m, k) + noise*torch.randn(20000, N)
        return float(((E(c) > 0) == (m > 0)).float().mean())
# ---------------- diffusion / bias ----------------
@torch.no_grad()
def diffusion(A, n=20000, seed=0):
    g = torch.Generator().manual_seed(seed); rng = np.random.default_rng(seed)
    k = torch.randint(0, 2, (n, N), generator=g).float()*2-1; c = rng.integers(0, 2**62, n, dtype=np.uint64)
    x = anc.int_to_pm(c); x1 = anc.int_to_pm(c+np.uint64(1)); y = torch.sign(A(x, k))
    j = torch.randint(0, N, (n,), generator=g)
    dk = (torch.sign(A(x, anc.flip(k, j))) != y).float().mean(1)
    dm = (torch.sign(A(anc.flip(x, j), k)) != y).float().mean(1)
    dn = (torch.sign(A(x1, k)) != y).float().mean(1)
    bias = (y > 0).float().mean(0) - 0.5
    return dict(key_flip=float(dk.mean()), ctr_bit_flip=float(dm.mean()), next_counter=float(dn.mean()), max_abs_bit_bias=float(bias.abs().max()), mean_abs_bit_bias=float(bias.abs().mean()))
