"""Bit-level Transformer next-block attack (GPU). Trains across many keys and tests on unseen keys.
usage (Kaggle): python gpu_attack.py SPEC [minutes]    e.g. lcg:0, aes:0, anc:aa:1, anc:hard4:1, deb:1"""
import sys, json, time, math, os, numpy as np, torch, torch.nn as nn
import attacks
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
def make(spec):
    if spec.startswith('deb:'):
        import debernardi
        npg = debernardi.NPGen(debernardi.load(int(spec.split(':')[1])))
        return lambda k: debernardi.DebGen(int(spec.split(':')[1]), k, npg)
    import evaluate; return evaluate.make(spec)
class BitGPT(nn.Module):
    def __init__(s, T, d=256, L=6, h=8):
        super().__init__(); s.emb = nn.Embedding(3, d); s.pos = nn.Parameter(torch.randn(T, d)*0.02)
        layer = nn.TransformerEncoderLayer(d, h, 4*d, 0.0, batch_first=True, norm_first=True, activation='gelu')
        s.tr = nn.TransformerEncoder(layer, L); s.ln = nn.LayerNorm(d); s.out = nn.Linear(d, 1)
        s.register_buffer('mask', torch.triu(torch.full((T, T), float('-inf')), 1))
    def forward(s, t):   # t: (B,T) tokens in {0,1}; predicts token i+1 from 0..i (token 2 = start)
        x = s.emb(t) + s.pos[:t.shape[1]]; return s.out(s.ln(s.tr(x, mask=s.mask[:t.shape[1], :t.shape[1]])))[..., 0]
def run(spec, minutes=20, ctx=4, n_train=2048, per_key=400, n_test=64, seed=0, bs=256):
    rng = np.random.default_rng(seed); torch.manual_seed(seed); mk = make(spec)
    Xtr, _ = attacks.windows_fast(mk, n_train, per_key, ctx+1, rng, 0)
    Xte, ite = attacks.windows_fast(mk, n_test, per_key, ctx+1, rng, 10**6)
    def tok(X): X = torch.tensor(X.reshape(len(X), -1).astype(np.int64)); return torch.cat([torch.full((len(X), 1), 2), X], 1)
    tr, te = tok(Xtr), tok(Xte); T = tr.shape[1]-1; tgt0 = 64*ctx          # positions predicting the final block
    m = BitGPT(T).to(dev); o = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda', enabled=dev == 'cuda'); t0 = time.time(); step = 0
    while time.time()-t0 < minutes*60:
        b = tr[torch.randint(0, len(tr), (bs,))].to(dev)
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == 'cuda'):
            lo = m(b[:, :-1]); l = nn.functional.binary_cross_entropy_with_logits(lo.float(), b[:, 1:].float())
        o.zero_grad(); scaler.scale(l).backward(); scaler.step(o); scaler.update(); step += 1
    m.eval(); acc = []; ce = []
    with torch.no_grad():
        for i in range(0, len(te), 1024):
            b = te[i:i+1024].to(dev); lo = m(b[:, :-1]).float()[:, tgt0:]; y = b[:, 1+tgt0:].float()
            acc.append(((lo > 0).float() == y).float().mean(1).cpu().numpy())
            ce.append((nn.functional.binary_cross_entropy_with_logits(lo, y, reduction='none').mean(1)/math.log(2)).cpu().numpy())
    acc = np.concatenate(acc); ce = np.concatenate(ce)
    r = dict(spec=spec, minutes=minutes, steps=step, device=dev,
             gpt_bit_acc=attacks.boot_ci([acc[ite == k].mean() for k in range(n_test)]),
             gpt_bits_per_bit=attacks.boot_ci([ce[ite == k].mean() for k in range(n_test)]))
    os.makedirs('results/gpu', exist_ok=True); json.dump(r, open(f"results/gpu/{spec.replace(':', '_')}.json", 'w'), indent=1); print(json.dumps(r)); return r
if __name__ == '__main__':
    run(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 20)
