"""ANC-based generators: model, training variants, counter-mode generator.
Variants
  paper : objective as written in the manuscript (Alice+Bob minimise Bob's loss only)
  aa    : Abadi & Andersen (2016) objective (Bob loss + Eve-at-chance term)
  hard  : aa + next-block predictor adversary + key/counter diffusion + balance/decorrelation losses
"""
import torch, torch.nn as nn, numpy as np, time, json, sys, os
N = 64
class Net(nn.Module):
    """Abadi-Andersen 'mix and transform' network (FC + 1-D convolutions)."""
    def __init__(s, i):
        super().__init__(); s.f = nn.Linear(i, 2*N)
        s.c = nn.Sequential(nn.Conv1d(1,2,4,padding=2), nn.Sigmoid(), nn.Conv1d(2,4,2,stride=2),
                            nn.Sigmoid(), nn.Conv1d(4,4,1), nn.Sigmoid(), nn.Conv1d(4,1,1), nn.Tanh())
    def forward(s, *x):
        h = torch.sigmoid(s.f(torch.cat(x,1))).unsqueeze(1)
        return s.c(h)[:, 0, :N]
class NetL(nn.Module):
    """larger variant (ANC-L): three hidden layers of 256 units (ReLU) and a tanh output"""
    def __init__(s, i):
        super().__init__(); s.m = nn.Sequential(nn.Linear(i, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, N), nn.Tanh())
    def forward(s, *x): return s.m(torch.cat(x, 1))
class NetW(nn.Module):
    """wider and deeper mix-and-transform variant (ANC-W): FC to 256 units, five convolutions with 4-8 channels"""
    def __init__(s, i):
        super().__init__(); s.f = nn.Linear(i, 4*N)
        s.c = nn.Sequential(nn.Conv1d(1,4,4,padding=2), nn.Sigmoid(), nn.Conv1d(4,8,2,stride=2), nn.Sigmoid(), nn.Conv1d(8,8,2,stride=2),
                            nn.Sigmoid(), nn.Conv1d(8,4,1), nn.Sigmoid(), nn.Conv1d(4,1,1), nn.Tanh())
    def forward(s, *x):
        h = torch.sigmoid(s.f(torch.cat(x,1))).unsqueeze(1)
        return s.c(h)[:, 0, :N]
ARCH = {'conv': Net, 'L': NetL, 'W': NetW}
class Pred(nn.Module):
    """next-block predictor adversary used only by the hardened variant"""
    def __init__(s): super().__init__(); s.m = nn.Sequential(nn.Linear(N,256), nn.ReLU(), nn.Linear(256,256), nn.ReLU(), nn.Linear(256,N), nn.Tanh())
    def forward(s, x): return s.m(x)
def rbits(n): return torch.randint(0,2,(n,N)).float()*2-1
def int_to_pm(v):
    """uint64 array -> (n,64) tensor of +-1, MSB first"""
    v = np.asarray(v, dtype=np.uint64)
    b = np.unpackbits(v.astype('>u8').view(np.uint8).reshape(-1,8), axis=1)
    return torch.from_numpy(b.astype(np.float32)*2-1)
def rand_ctr(n, g):
    x = g.integers(0, 2**63, n, dtype=np.uint64)
    return int_to_pm(x), int_to_pm(x+np.uint64(1))
def flip(x, j=None):
    x = x.clone(); n = len(x)
    j = torch.randint(0, N, (n,)) if j is None else j
    x[torch.arange(n), j] *= -1; return x
def train(variant, seed, steps=12000, bs=128, noise=0.05, lr=1e-3, log_every=500, out='models', init=None, lam=1.0, tag=None, arch='conv'):
    torch.manual_seed(seed); g = np.random.default_rng(seed); torch.set_num_threads(1)
    Cls = ARCH[arch]; A, B, E = Cls(2*N), Cls(2*N), Cls(N)
    if init:   # hardened variant is fine-tuned from a converged aa model (curriculum)
        st = torch.load(init); A.load_state_dict(st['A']); B.load_state_dict(st['B']); E.load_state_dict(st['E'])
    oab = torch.optim.Adam([*A.parameters(), *B.parameters()], lr); oe = torch.optim.Adam(E.parameters(), lr)
    if variant == 'hard':
        P = Pred(); op = torch.optim.Adam(P.parameters(), lr)
    log = []; t0 = time.time()
    for it in range(steps):
        m, k = rbits(bs), rbits(bs); c = A(m, k); cn = c + noise*torch.randn_like(c)
        lb = (m - B(cn, k)).abs().sum(1).mean()/2                 # Bob bit errors (L1/2 per Abadi-Andersen)
        le = (m - E(cn)).abs().sum(1).mean()/2
        if variant == 'paper':
            loss = lb/N
        else:
            loss = lb/N + ((N/2 - le)**2)/(N/2)**2
        if variant == 'hard':
            x0, x1 = rand_ctr(bs, g); y0, y1 = A(x0, k), A(x1, k)
            lp = (y1 - P(y0)).abs().sum(1).mean()/2                 # predictor errors on next block
            lpred = ((N/2 - lp)**2)/(N/2)**2
            dk = ((A(x0, flip(k)) - y0).abs()/2).mean(1)            # key-bit diffusion, target 0.5
            dm = ((A(flip(x0), k) - y0).abs()/2).mean(1)            # counter-bit diffusion, target 0.5
            ldiff = ((dk-0.5)**2).mean() + ((dm-0.5)**2).mean()
            z = torch.cat([y0, y1]); lbal = (z.mean(0)**2).mean()
            zc = z - z.mean(0); cov = zc.T @ zc / len(z); sd = cov.diag().clamp_min(1e-4).sqrt()
            corr = cov/sd[:,None]/sd[None]; lcor = ((corr - torch.diag(corr.diag()))**2).sum()/(N*(N-1))
            lsat = (1 - z.abs()).mean()                              # push outputs to +-1 so sign extraction is faithful
            w = lam*min(1.0, (it+1)/2000)                            # hardening weight, ramped in over 2000 steps
            loss = loss + w*(lpred + 4*ldiff + lbal + lcor + 0.1*lsat)
        oab.zero_grad(); loss.backward(); oab.step()
        for _ in range(2):
            m, k = rbits(bs), rbits(bs)
            with torch.no_grad(): c = A(m, k) + noise*torch.randn(bs, N)
            le2 = (m - E(c)).abs().sum(1).mean()/2; oe.zero_grad(); le2.backward(); oe.step()
            if variant == 'hard':
                x0, x1 = rand_ctr(bs, g)
                with torch.no_grad(): y0, y1 = A(x0, k), A(x1, k)
                lp2 = (y1 - P(y0)).abs().sum(1).mean()/2; op.zero_grad(); lp2.backward(); op.step()
        if (it+1) % log_every == 0:
            r = dict(step=it+1, bob_err=lb.item()/N, eve_err=le.item()/N, t=round(time.time()-t0))
            if variant == 'hard': r.update(pred_err=lp.item()/N, dk=dk.mean().item(), dm=dm.mean().item())
            log.append(r); print(r, flush=True)
    os.makedirs(out, exist_ok=True)
    torch.save(dict(A=A.state_dict(), B=B.state_dict(), E=E.state_dict()), f'{out}/{tag or variant}_s{seed}.pt')
    json.dump(log, open(f'{out}/{tag or variant}_s{seed}_log.json','w'))
def load(variant, seed, d='models'):   # variant may be a tag such as hard0.25; tags starting with 'L' use the larger network
    s = torch.load(f'{d}/{variant}_s{seed}.pt'); Cls = NetL if variant.startswith('L') else (NetW if variant.startswith('W') else Net); A, B, E = Cls(2*N), Cls(2*N), Cls(N)
    A.load_state_dict(s['A']); B.load_state_dict(s['B']); E.load_state_dict(s['E']); return A, B, E
class ANCGen:
    """Counter-mode generator: block_i = sign(Alice(counter_i, K)); 64 bits per call."""
    def __init__(s, A, key_pm): s.A, s.k = A.eval(), key_pm.reshape(1, N)
    @torch.no_grad()
    def blocks(s, start, n):
        x = int_to_pm(np.arange(start, start+n, dtype=np.uint64))
        return (s.A(x, s.k.expand(n, N)) > 0).numpy().astype(np.uint8)   # (n,64) bits
if __name__ == '__main__':
    v, sd, st = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    if v[0] in 'LW':                   # larger architectures: Laa/Waa, Lhard1/Whard1, ...
        a, w = v[0], v[1:]
        if w == 'aa': train('aa', sd, st, 128, arch=a, tag=a+'aa')
        else: train('hard', sd, st, 128, init=f'models/{a}aa_s{sd}.pt', lam=float(w[4:]), tag=v, arch=a)
    elif v.startswith('hard'):            # e.g. hard0.25 -> hardening weight 0.25, fine-tuned from aa_s{seed}
        lam = float(v[4:]); train('hard', sd, st, 128, init=f'models/aa_s{sd}.pt', lam=lam, tag=f'hard{v[4:]}')
    elif v == 'gan':
        import gan; gan.train(sd, st)
    else: train(v, sd, st, 128)
