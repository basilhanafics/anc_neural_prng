"""Faithful re-implementation of the predictive-GAN PRNG of De Bernardi, Khouzani and Malacaria (2018/2019).
Generator: inputs seed s and offset o (16-bit values, fed as raw numbers as in the paper), four dense layers of 30 units with
leaky ReLU, 8 outputs with a modulo-2^16 activation; each call yields 8 x 16 = 128 bits.
Predictor: sees the first 7 outputs and predicts the 8th; four Conv1d layers (4 filters, kernel 2, stride 1), max pooling,
dense 4, dense 1. Loss: absolute difference. Adam, learning rate 0.02, batch 2048, one generator update per three predictor
updates. Paper trains for 200,000 steps.
Choices not specified in the paper: predictor activations (leaky ReLU), predictor input/output scaled by 2^-16 (an
equivalent re-parameterisation that only helps the predictor), random (s, o) pairs during training."""
import torch, torch.nn as nn, numpy as np, sys, json, time
M = 65536.0
class G(nn.Module):
    def __init__(s):
        super().__init__(); L = []; d = 2
        for _ in range(4): L += [nn.Linear(d, 30), nn.LeakyReLU()]; d = 30
        s.h = nn.Sequential(*L); s.o = nn.Linear(30, 8)
    def forward(s, seed, off):                     # seed, off: float tensors (n,)
        return torch.remainder(s.o(s.h(torch.stack([seed, off], 1))), M)
class P(nn.Module):
    def __init__(s):
        super().__init__(); a = nn.LeakyReLU()
        s.c = nn.Sequential(nn.Conv1d(1, 4, 2), a, nn.Conv1d(4, 4, 2), a, nn.Conv1d(4, 4, 2), a, nn.Conv1d(4, 4, 2), a, nn.MaxPool1d(2))
        s.f = nn.Sequential(nn.Linear(4, 4), a, nn.Linear(4, 1))
    def forward(s, x7): return s.f(s.c(x7.unsqueeze(1)/M).flatten(1))[:, 0]*M
def train(seed, steps=200000, bs=2048, lr=0.02, log_every=5000):
    torch.manual_seed(seed); torch.set_num_threads(1)
    g, p = G(), P(); og = torch.optim.Adam(g.parameters(), lr); op = torch.optim.Adam(p.parameters(), lr)
    log = []; t = time.time()
    def batch(): return torch.randint(0, 65536, (bs,)).float(), torch.randint(0, 65536, (bs,)).float()
    for it in range(steps):
        s_, o_ = batch(); y = g(s_, o_); lg = -(p(y[:, :7]) - y[:, 7]).abs().mean()
        og.zero_grad(); lg.backward(); og.step()
        for _ in range(3):
            s_, o_ = batch()
            with torch.no_grad(): y = g(s_, o_)
            lp = (p(y[:, :7]) - y[:, 7]).abs().mean(); op.zero_grad(); lp.backward(); op.step()
        if (it+1) % log_every == 0:
            log.append(dict(step=it+1, pred_mae=lp.item(), t=round(time.time()-t))); print(log[-1], flush=True)
    torch.save(g.state_dict(), f'models/deb_s{seed}.pt'); json.dump(log, open(f'models/deb_s{seed}_log.json', 'w'))
def load(seed):
    g = G(); g.load_state_dict(torch.load(f'models/deb_s{seed}.pt')); return g.eval()
class NPGen:
    """float64 NumPy inference (offsets beyond 2^24 need double precision). Returns 16-bit words."""
    def __init__(s, g):
        sd = g.state_dict(); s.W = [(sd[f'h.{2*i}.weight'].double().numpy(), sd[f'h.{2*i}.bias'].double().numpy()) for i in range(4)]
        s.Wo = (sd['o.weight'].double().numpy(), sd['o.bias'].double().numpy())
    def words(s, seed, off):                         # seed scalar or array, off array -> (n,8) uint16
        x = np.stack([np.broadcast_to(np.asarray(seed, np.float64), off.shape), off.astype(np.float64)], 1)
        for W, b in s.W: x = x @ W.T + b; x = np.where(x > 0, x, 0.01*x)
        y = np.mod(x @ s.Wo[0].T + s.Wo[1], M)
        return (np.rint(y).astype(np.int64) % 65536).astype(np.uint16)
class DebGen:
    """64-bit block interface for attacks: call o gives 128 bits = blocks 2o and 2o+1. key = 16-bit seed."""
    name = 'De Bernardi predictive GAN (reproduction)'
    def __init__(s, model_seed, key_seed, npg=None):
        s.npg = npg or NPGen(load(model_seed)); s.seed = int(np.random.default_rng(key_seed).integers(0, 65536))
    def blocks(s, start, n):
        o0 = start//2; o1 = (start+n+1)//2 + 1
        w = s.npg.words(s.seed, np.arange(o0, o1)).astype('>u2')
        bits = np.unpackbits(w.view(np.uint8).reshape(-1, 16), axis=1).reshape(-1, 64)
        k = start - 2*o0; return bits[k:k+n]
if __name__ == '__main__':
    train(int(sys.argv[1]), int(sys.argv[2]))
