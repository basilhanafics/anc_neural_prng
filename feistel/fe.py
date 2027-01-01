import os as _os; ANC_ROOT = _os.environ.get('ANC_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
"""ANC-Feistel generator: a 128-bit balanced Feistel network whose round function is an ANC-trained Alice.
state (L, R) in {-1,+1}^64 x {-1,+1}^64; L0 = counter (64 bits), R0 = all +1 (public constant)
round i: L, R <- R, L * sign(F(R, K_i))   (product of +-1 vectors = XOR of bits)
subkeys: K_i = rot(K, 7i) * C_i   with C_i public round constants (fixed seed, nothing-up-my-sleeve)
output: the final (L, R), 128 bits per counter value."""
import sys, numpy as np, torch, torch.nn as nn
sys.path.insert(0, f'{ANC_ROOT}'); import anc
N = 64; RMAX = 128; ROT = 5   # lane rotation applied to the new right half each round (0 = plain Feistel)
C = torch.tensor(np.random.default_rng(20261230).integers(0, 2, (RMAX, N)), dtype=torch.float32)*2-1
def subkeys(key_pm, r):   # key_pm (B,64) -> (r,B,64)
    return torch.stack([torch.roll(key_pm, 7*i, dims=-1)*C[i] for i in range(r)])
class LinF(nn.Module):        # ablation: linear round function F(R,K) = R XOR K
    def forward(s, x, k): return x*k
def load_F(kind, seed):
    if kind == 'trained': A = anc.load('aa', seed)[0]
    elif kind == 'untrained': torch.manual_seed(1000+seed); A = anc.Net(2*N)
    elif kind == 'untrainedL': torch.manual_seed(1000+seed); A = anc.NetL(2*N)   # random ReLU MLP, same input/output shape
    elif kind == 'linear': A = LinF()
    elif kind.startswith('rf_'):
        import rf_train; A = rf_train.RF('tanh512' if 'tanh512' in kind else 'relu256'); A.load_state_dict(torch.load(f'{ANC_ROOT}/models/{kind}_s{seed}.pt'))
    A.eval()
    for p in A.parameters(): p.requires_grad_(False)
    return A
@torch.no_grad()
def feistel(F, ctr_pm, key_pm, r, soft=None, rot=None):
    rot = ROT if rot is None else rot
    L = ctr_pm; R = torch.ones_like(ctr_pm); K = subkeys(key_pm, r)
    for i in range(r):
        f = F(R, K[i]); f = torch.sign(f) if soft is None else torch.tanh(soft*f)
        L, R = R, torch.roll(L*f, rot, dims=1)
    return torch.cat([L, R], 1)
def feistel_grad(F, ctr_pm, key_pm, r, beta, rot=None):   # differentiable relaxation for key-recovery attacks
    rot = ROT if rot is None else rot
    L = ctr_pm; R = torch.ones_like(ctr_pm); K = subkeys(key_pm, r)
    for i in range(r): L, R = R, torch.roll(L*torch.tanh(beta*F(R, K[i])), rot, dims=1)
    return torch.cat([L, R], 1)
@torch.no_grad()
def avalanche(F, r, n=4000, seed=0, rot=None):
    g = torch.Generator().manual_seed(seed); rng = np.random.default_rng(seed)
    k = torch.randint(0, 2, (n, N), generator=g).float()*2-1; c = rng.integers(0, 2**62, n, dtype=np.uint64)
    x = anc.int_to_pm(c); y = feistel(F, x, k, r, rot=rot)
    j = torch.randint(0, N, (n,), generator=g)
    dc = (feistel(F, anc.flip(x, j), k, r, rot=rot) != y).float().mean(1)
    dk = (feistel(F, x, anc.flip(k, j), r, rot=rot) != y).float().mean(1)
    dn = (feistel(F, anc.int_to_pm(c+np.uint64(1)), k, r, rot=rot) != y).float().mean(1)
    bias = (y > 0).float().mean(0) - .5
    return dict(ctr_flip=float(dc.mean()), ctr_flip_min=float(dc.min()), key_flip=float(dk.mean()), key_flip_min=float(dk.min()),
                next_ctr=float(dn.mean()), max_bit_bias=float(bias.abs().max()))
class Gen:   # for the next-block attack harness: 128-bit output split into two 64-bit blocks per counter
    def __init__(s, F, r, key_seed):
        g = torch.Generator().manual_seed(key_seed); s.k = (torch.randint(0, 2, (N,), generator=g).float()*2-1)[None]; s.F, s.r = F, r
    def blocks(s, start, n):
        m = (n+1)//2; out = []
        for st in range(start, start+m, 1 << 14):
            b = min(1 << 14, start+m-st); x = anc.int_to_pm(np.arange(st, st+b, dtype=np.uint64))
            out.append((feistel(s.F, x, s.k.expand(b, N), s.r) > 0).numpy().astype(np.uint8).reshape(-1, N))
        return np.concatenate(out)[:n]
if __name__ == '__main__':
    import json; torch.set_num_threads(2); res = {}
    for kind, seeds in (('trained', (1, 4, 6, 8, 10)), ('untrainedL', (1, 2, 3)), ('untrained', (1,)), ('linear', (1,))):
        for s in seeds:
            F = load_F(kind, s)
            for r in (4, 8, 12, 16, 20, 24, 32):
                a = avalanche(F, r); res[f'{kind}_s{s}_r{r}'] = a
                print(kind, s, r, {k: round(v, 3) for k, v in a.items()}, flush=True)
    json.dump(res, open('results/feistel/avalanche_rot.json', 'w'), indent=1)
