"""Baseline: predictive-GAN PRNG in the spirit of De Bernardi et al. (2018), re-implemented in counter mode.
G(key, counter) -> 64 outputs; predictor P sees the first 48 output bits and predicts the last 16; G maximises P's error."""
import torch, torch.nn as nn, numpy as np, sys, json, time
from anc import N, rbits, rand_ctr
class G(nn.Module):
    def __init__(s): super().__init__(); s.m = nn.Sequential(nn.Linear(2*N,128), nn.LeakyReLU(), nn.Linear(128,128), nn.LeakyReLU(), nn.Linear(128,128), nn.LeakyReLU(), nn.Linear(128,N), nn.Tanh())
    def forward(s, x, k): return s.m(torch.cat([x,k],1))
class P(nn.Module):
    def __init__(s): super().__init__(); s.m = nn.Sequential(nn.Linear(48,128), nn.LeakyReLU(), nn.Linear(128,128), nn.LeakyReLU(), nn.Linear(128,16), nn.Tanh())
    def forward(s, y): return s.m(y[:, :48])
def train(seed, steps=10000, bs=128):
    torch.manual_seed(seed); torch.set_num_threads(1); g = np.random.default_rng(seed)
    gen, pr = G(), P(); og = torch.optim.Adam(gen.parameters(), 1e-3); op = torch.optim.Adam(pr.parameters(), 1e-3)
    log = []; t = time.time()
    for it in range(steps):
        x, _ = rand_ctr(bs, g); k = rbits(bs); y = gen(x, k)
        lp = (y[:, 48:] - pr(y)).abs().mean()/2
        lg = (0.5 - lp)**2 * 4 + (y.mean(0)**2).mean()          # predictor at chance + bit balance
        og.zero_grad(); lg.backward(); og.step()
        for _ in range(2):
            x, _ = rand_ctr(bs, g); k = rbits(bs)
            with torch.no_grad(): y = gen(x, k)
            l = (y[:, 48:] - pr(y)).abs().mean()/2; op.zero_grad(); l.backward(); op.step()
        if (it+1) % 500 == 0: log.append(dict(step=it+1, pred_err=l.item(), t=round(time.time()-t))); print(log[-1], flush=True)
    torch.save(gen.state_dict(), f'models/gan_s{seed}.pt'); json.dump(log, open(f'models/gan_s{seed}_log.json','w'))
def load(seed): m = G(); m.load_state_dict(torch.load(f'models/gan_s{seed}.pt')); return m.eval()
if __name__ == '__main__': train(int(sys.argv[1]))
