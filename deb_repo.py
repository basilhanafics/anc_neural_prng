"""Faithful torch port of De Bernardi's repository (src/components/*): generator = 5 Dense layers (widths 2,32,32,32,8),
every layer scaled_sigmoid(65535) = 65535*sigmoid(x), Keras defaults (glorot_uniform, zero bias); predictor = 4 Conv1D(4,k=2,same)
+ MaxPool(2,1) + Dense(4) + Dense(1), all scaled_sigmoid; losses |t-p|/max; Adam(lr .01, beta1=.9999, beta2=.9999); batch 2048;
adv_mul 3; each batch uses ONE seed and ONE offset (random_offsets=False), as in get_input_batch_tf.
Evaluation input as in get_eval_input_numpy: seed fixed at 10, offset 0,1,2,...; output values written as 16-bit integers."""
import sys, json, time, numpy as np, torch, torch.nn as nn
torch.set_num_threads(4); MAX = 65535.
def glorot(l): nn.init.xavier_uniform_(l.weight); nn.init.zeros_(l.bias); return l
class SS(nn.Module):
    def forward(s, x): return MAX*torch.sigmoid(x)
def gen(): return nn.Sequential(*[m for a, b in [(2,2),(2,32),(32,32),(32,32),(32,8)] for m in (glorot(nn.Linear(a,b)), SS())])
class Pred(nn.Module):
    def __init__(s):
        super().__init__(); s.c = nn.ModuleList([glorot(nn.Conv1d(1 if i == 0 else 4, 4, 2)) for i in range(4)]); s.d1 = glorot(nn.Linear(4*6, 4)); s.d2 = glorot(nn.Linear(4, 1))
    def forward(s, x):
        x = x[:, None]
        for c in s.c: x = MAX*torch.sigmoid(c(nn.functional.pad(x, (0, 1))))   # Keras 'same' padding for k=2: pad right by 1
        x = nn.functional.max_pool1d(x, 2, 1).flatten(1); return MAX*torch.sigmoid(s.d2(MAX*torch.sigmoid(s.d1(x))))
def batch(bs, g):
    s = torch.rand((), generator=g)*MAX; o = torch.rand((), generator=g)*bs
    return torch.stack([s.expand(bs), o.expand(bs)], 1)
def train(seed, steps, bs=2048):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); G, P = gen(), Pred()
    oG = torch.optim.Adam(G.parameters(), .01, betas=(.9999, .9999)); oP = torch.optim.Adam(P.parameters(), .01, betas=(.9999, .9999)); hist = []
    for t in range(steps):
        for _ in range(3):
            with torch.no_grad(): y = G(batch(bs, g))
            lp = ((y[:, 7:] - P(y[:, :7])).abs()/MAX).mean(); oP.zero_grad(); lp.backward(); oP.step()
        y = G(batch(bs, g)); lg = (1 - (y[:, 7:] - P(y[:, :7])).abs()/MAX).mean(); oG.zero_grad(); lg.backward(); oG.step()
        if t % 50 == 0: hist.append((t, float(lp), float(lg)))
    return G, hist
@torch.no_grad()
def evaluate(G, n=1 << 16):
    x = torch.stack([torch.full((n,), 10.), torch.arange(n).float()], 1); y = G(x).numpy()
    w = np.floor(y).astype(np.int64).clip(0, 65535)            # 16-bit words (decode_nist writes uint16 binary)
    flat = w.ravel(); bits = np.unpackbits(flat.astype('>u2').view(np.uint8))
    sat = float(((y < 1) | (y > 65534)).mean())
    d2 = w[2:] - 2*w[1:-1] + w[:-2]                              # Proposition 2 with no modulo: second difference per output
    return dict(distinct_words=int(len(np.unique(flat))), frac_saturated_outputs=sat, ones_frac=float(bits.mean()),
                frac_words_constant_across_offsets=float((w[1:] == w[:-1]).mean()),
                order2_recurrence_holds_abs_le_2=float((np.abs(d2) <= 2).mean()),
                order2_exact=float((d2 == 0).mean()))
if __name__ == '__main__':
    out = {}
    for seed in (1, 2):
        torch.manual_seed(seed); G0 = gen(); out[f'untrained_s{seed}'] = evaluate(G0)
        for steps in (50, 300):
            t0 = time.time(); G, h = train(seed, steps); r = evaluate(G); r['train_s'] = round(time.time()-t0); r['last_losses'] = h[-1]
            out[f'trained{steps}_s{seed}'] = r; print(seed, steps, r, flush=True)
    json.dump(out, open('results/deb/deb_repo.json', 'w'), indent=1); print(json.dumps(out, indent=1))
