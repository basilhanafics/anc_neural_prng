"""Re-implementation of the best LSTM-based (seed, offset) generator of Harshvardhan (2022, MSc thesis, South Dakota State
University), which extends De Bernardi et al.: one LSTM layer of 32 cells whose gates use leaky ReLU instead of sigmoid,
three fully connected layers of 32 units (leaky ReLU), 8 outputs with a modulo-2^16 activation. Adversary: LSTM predictor
(8 cells then 1 cell, tanh replaced by leaky ReLU) that sees the first 7 outputs and predicts the 8th. Adam, lr 0.01,
batch size 1, 10,000 steps, three predictor updates per generator update, absolute-error loss.
Choices the thesis does not state: (seed, offset) is fed as one time step with two features (zero initial state), the cell
candidate and output activations stay tanh, the predictor input is scaled by 2^-16."""
import torch, torch.nn as nn, numpy as np, sys, json, time
M = 65536.0
lrelu = nn.functional.leaky_relu
class LSTMGen(nn.Module):
    def __init__(s, H=32):
        super().__init__(); s.H = H; s.x = nn.Linear(2, 4*H)          # one step, zero initial state: recurrent weights unused
        s.fc = nn.Sequential(nn.Linear(H, 32), nn.LeakyReLU(), nn.Linear(32, 32), nn.LeakyReLU(), nn.Linear(32, 32), nn.LeakyReLU(), nn.Linear(32, 8))
    def forward(s, seed, off):
        z = s.x(torch.stack([seed, off], 1)); i, f, g, o = z.chunk(4, 1)
        c = lrelu(i) * torch.tanh(g); h = lrelu(o) * torch.tanh(c)
        return torch.remainder(s.fc(h), M)
class LSTMPred(nn.Module):
    def __init__(s):
        super().__init__(); s.c1 = nn.Linear(1+8, 4*8); s.c2 = nn.Linear(8+1, 4*1)
    @staticmethod
    def cell(lin, x, h, c):
        i, f, g, o = lin(torch.cat([x, h], 1)).chunk(4, 1)
        c = lrelu(f)*c + lrelu(i)*lrelu(g); return lrelu(o)*lrelu(c), c
    def forward(s, x7):
        x7 = x7/M; B = len(x7); h1 = c1 = torch.zeros(B, 8); h2 = c2 = torch.zeros(B, 1)
        for t in range(7):
            h1, c1 = s.cell(s.c1, x7[:, t:t+1], h1, c1); h2, c2 = s.cell(s.c2, h1, h2, c2)
        return h2[:, 0]*M
def train(seed, steps=10000, lr=0.01):
    torch.manual_seed(seed); torch.set_num_threads(1); g, p = LSTMGen(), LSTMPred()
    og = torch.optim.Adam(g.parameters(), lr); op = torch.optim.Adam(p.parameters(), lr); log = []; t = time.time()
    def b(): return torch.randint(0, 65536, (1,)).float(), torch.randint(0, 65536, (1,)).float()
    for it in range(steps):
        y = g(*b()); lg = -(p(y[:, :7]) - y[:, 7]).abs().mean(); og.zero_grad(); lg.backward(); og.step()
        for _ in range(3):
            with torch.no_grad(): y = g(*b())
            lp = (p(y[:, :7]) - y[:, 7]).abs().mean(); op.zero_grad(); lp.backward(); op.step()
        if (it+1) % 1000 == 0:
            with torch.no_grad():   # evaluation MAE on a fresh batch of 2048
                s_, o_ = torch.randint(0, 65536, (2048,)).float(), torch.randint(0, 65536, (2048,)).float(); y = g(s_, o_)
                mae = (p(y[:, :7]) - y[:, 7]).abs().mean().item()
            log.append(dict(step=it+1, pred_mae=mae, t=round(time.time()-t))); print(log[-1], flush=True)
    torch.save(g.state_dict(), f'models/lstmgen_s{seed}.pt'); json.dump(log, open(f'models/lstmgen_s{seed}_log.json', 'w'))
def load(seed):
    g = LSTMGen(); g.load_state_dict(torch.load(f'models/lstmgen_s{seed}.pt')); return g.double().eval()
def words(g, seed, off):
    with torch.no_grad():
        y = g(torch.full((len(off),), float(seed), dtype=torch.float64), torch.tensor(off, dtype=torch.float64)).numpy()
    return (np.rint(y).astype(np.int64) % 65536)
class Gen:
    """64-bit block interface; key = 16-bit seed"""
    def __init__(s, g, key_seed): s.g = g; s.seed = int(np.random.default_rng(key_seed).integers(0, 65536))
    def blocks(s, start, n):
        o0 = start//2; o1 = (start+n+1)//2 + 1
        w = words(s.g, s.seed, np.arange(o0, o1)).astype('>u2')
        bits = np.unpackbits(w.view(np.uint8).reshape(-1, 16), axis=1).reshape(-1, 64); k = start - 2*o0; return bits[k:k+n]
if __name__ == '__main__': train(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 10000)
