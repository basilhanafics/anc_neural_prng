"""Train a round function F(R, K): {+-1}^64 x {+-1}^64 -> R^64 (sign = output bits) for the ANC-Feistel generator.
Same architecture for every variant: MLP 128 -> 256 -> 256 -> 64 (ReLU hidden, linear output).
Variants
  R  : random initialisation, no training (baseline)
  D  : design criteria only (balance, strict avalanche w.r.t. R and K bits, output decorrelation, saturation); no adversary
  A  : ANC only (Abadi-Andersen: Bob must decrypt R from (F, K), Eve must fail from F alone)
  AD : ANC + design criteria (proposed)
usage: rf_train.py VARIANT SEED [STEPS]"""
import sys, json, time, numpy as np, torch, torch.nn as nn
torch.set_num_threads(1); N = 64
def mlp(i, o, h=256, act=nn.ReLU): return nn.Sequential(nn.Linear(i, h), act(), nn.Linear(h, h), act(), nn.Linear(h, o))
ARCHS = {'relu256': dict(h=256, act=nn.ReLU), 'tanh512': dict(h=512, act=nn.Tanh)}
class RF(nn.Module):
    def __init__(s, arch='relu256'): super().__init__(); s.f = mlp(2*N, N, **ARCHS[arch])
    def forward(s, x, k): return s.f(torch.cat([x, k], 1))
def rb(b, g): return torch.randint(0, 2, (b, N), generator=g).float()*2-1
def flip_rand(x, g):
    j = torch.randint(0, N, (x.shape[0],), generator=g); y = x.clone(); y[torch.arange(len(j)), j] *= -1; return y
def design_loss(F, m, k, g):
    y = torch.tanh(F(m, k))
    bal = (y.mean(0)**2).mean()
    sat = (1 - y**2).mean()
    p_m = ((1 - y*torch.tanh(F(flip_rand(m, g), k)))/2).mean(0)      # per-output-bit flip prob, one input bit of R flipped
    p_k = ((1 - y*torch.tanh(F(m, flip_rand(k, g))))/2).mean(0)
    sac = ((p_m - .5)**2).mean() + ((p_k - .5)**2).mean()
    yc = y - y.mean(0); C = (yc.T @ yc)/len(y); d = torch.sqrt(torch.diag(C) + 1e-6); Cr = C/(d[:, None]*d[None])
    dec = ((Cr - torch.diag(torch.diag(Cr)))**2).sum()/(N*(N-1))
    return 4*bal + .5*sat + 8*sac + 4*dec, dict(bal=float(bal), sat=float(sat), sac=float(sac), dec=float(dec))
def st(f):   # straight-through sign: exact +-1 forward, tanh gradient backward
    t = torch.tanh(f); return torch.sign(f) + t - t.detach()
def flip_idx(x, g):
    j = torch.randint(0, N, (x.shape[0],), generator=g); y = x.clone(); y[torch.arange(len(j)), j] *= -1
    return y, nn.functional.one_hot(j, N).float()
def train(var, seed, steps=6000, bs=512, arch='relu256', wbob=1.0):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); F = RF(arch); log = {}
    if var == 'R': return F, log
    params = list(F.parameters())
    if 'A' in var or var == 'DW':   # includes AS
        Bob, Eve = mlp(2*N, N), mlp(N, N); oB = torch.optim.Adam(Bob.parameters(), 1e-3); oE = torch.optim.Adam(Eve.parameters(), 1e-3)
    if var in ('G', 'GD'):   # discriminative GAN, WGAN-GP critic on (R, i, F(R), F(R^e_i)) vs (R, i, U, U')  [as in Okada et al.]
        Dn = mlp(4*N, 1); oD = torch.optim.Adam(Dn.parameters(), 1e-4, betas=(.5, .9))
    if var in ('P', 'PD'):   # predictive GAN: Pn predicts F(R^e_i) from (R, i, F(R))
        Pn = mlp(3*N, N); oP = torch.optim.Adam(Pn.parameters(), 1e-4, betas=(.5, .9))
    gan = var in ('G', 'GD', 'P', 'PD', 'AS')   # AS = ANC trained with the same optimiser settings as the GANs (control)
    oF = torch.optim.Adam(params, 1e-4, betas=(.5, .9)) if gan else torch.optim.Adam(params, 1e-3)
    for t in range(steps):
        m, k = rb(bs, g), rb(bs, g); loss = 0.; info = {}
        if 'A' in var or var == 'DW':
            for _ in range(2):   # Eve gets 2 updates per Alice/Bob update, as in Abadi-Andersen
                with torch.no_grad(): c = torch.tanh(F(m, k))
                le = (torch.tanh(Eve(c)) - m).abs().mean()/2; oE.zero_grad(); le.backward(); oE.step()
            c = torch.tanh(F(m, k)); lb = (torch.tanh(Bob(torch.cat([c, k], 1))) - m).abs().mean()/2
            le = (torch.tanh(Eve(c)) - m).abs().mean()/2
            loss = loss + (wbob if var == 'DW' else 1.0)*lb + ((.5 - le)**2)/.25; info.update(bob_err=float(lb), eve_err=float(le))
        if var in ('G', 'GD', 'P', 'PD'):
            m2, oh = flip_idx(m, g)
            if var in ('G', 'GD'):
                for _ in range(5):
                    with torch.no_grad(): fake = torch.cat([m, oh, torch.sign(F(m, k)), torch.sign(F(m2, k))], 1)
                    real = torch.cat([m, oh, rb(bs, g), rb(bs, g)], 1)
                    a = torch.rand(bs, 1, generator=g); x = (a*real + (1-a)*fake).requires_grad_(True)
                    gp = ((torch.autograd.grad(Dn(x).sum(), x, create_graph=True)[0].norm(dim=1) - 1)**2).mean()
                    ld = Dn(fake).mean() - Dn(real).mean() + 10*gp; oD.zero_grad(); ld.backward(); oD.step()
                fake = torch.cat([m, oh, st(F(m, k)), st(F(m2, k))], 1); lg = -Dn(fake).mean()
                loss = loss + lg; info.update(critic_loss=float(ld), g_loss=float(lg))
            else:   # predictor minimises cross-entropy; generator maximises it (non-saturating form collapsed to constant outputs in pilot runs)
                sm = lambda p, t: nn.functional.softplus(-p*t).mean()
                for _ in range(2):
                    with torch.no_grad(): y, y2 = torch.sign(F(m, k)), torch.sign(F(m2, k))
                    lp = sm(Pn(torch.cat([m, oh, y], 1)), y2); oP.zero_grad(); lp.backward(); oP.step()
                y, y2 = st(F(m, k)), st(F(m2, k)); p = Pn(torch.cat([m, oh, y], 1))
                loss = loss - sm(p, y2); info.update(pred_acc=float((torch.sign(p) == y2).float().mean()))
        if 'D' in var:  # D, AD, DW, GD, PD
            ld, di = design_loss(F, m, k, g); loss = loss + ld; info.update(di)
        oF.zero_grad();
        if 'A' in var or var == 'DW': oB.zero_grad()
        loss.backward()
        if gan: torch.nn.utils.clip_grad_norm_(params, 1.0)
        oF.step()
        if 'A' in var or var == 'DW': oB.step()
        if t % 500 == 0 or t == steps-1: log[t] = info
    return F, log
@torch.no_grad()
def single_round_metrics(F, n=20000, seed=99):
    g = torch.Generator().manual_seed(seed); m, k = rb(n, g), rb(n, g); y = F(m, k) > 0
    out = dict(bias_max=float(((y.float().mean(0)) - .5).abs().max()))
    for nm, (a, b) in (('sac_R', (flip_rand(m, g), k)), ('sac_K', (m, flip_rand(k, g)))):
        p = (F(a, b) > 0) != y; out[nm + '_mean'] = float(p.float().mean()); out[nm + '_maxdev'] = float((p.float().mean(0) - .5).abs().max())
    return out
@torch.no_grad()
def eval_bob_eve(F, seed, steps=3000):  # uses the default relu256 MLP for the probes   # post-hoc: fresh Bob (with key) and fresh Eve (without key) trained on the frozen F
    torch.manual_seed(seed+7); g = torch.Generator().manual_seed(seed+7); res = {}
    for who in ('bob', 'eve'):
        with torch.enable_grad():
            net = mlp(2*N if who == 'bob' else N, N); o = torch.optim.Adam(net.parameters(), 1e-3)
            for t in range(steps):
                m, k = rb(512, g), rb(512, g); c = torch.tanh(F(m, k)); inp = torch.cat([c, k], 1) if who == 'bob' else c
                l = nn.functional.soft_margin_loss(net(inp), m); o.zero_grad(); l.backward(); o.step()
        m, k = rb(20000, g), rb(20000, g); c = torch.tanh(F(m, k)); inp = torch.cat([c, k], 1) if who == 'bob' else c
        res[f'posthoc_{who}_bit_acc'] = float(((net(inp) > 0).float()*2-1 == m).float().mean())
    return res
if __name__ == '__main__':
    var, seed = sys.argv[1], int(sys.argv[2]); steps = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
    arch = sys.argv[4] if len(sys.argv) > 4 else 'relu256'; wbob = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
    tag = var + ('' if arch == 'relu256' else '_' + arch) + (f'_w{wbob:g}' if var == 'DW' else '')
    t0 = time.time(); F, log = train(var, seed, steps, arch=arch, wbob=wbob); torch.save(F.state_dict(), f'models/rf_{tag}_s{seed}.pt')
    r = dict(var=var, seed=seed, train_log=log, single_round=single_round_metrics(F), **eval_bob_eve(F, seed), train_s=round(time.time()-t0))
    r.update(tag=tag, arch=arch, wbob=wbob); json.dump(r, open(f'results/feistel/rf_{tag}_s{seed}.json', 'w'), indent=1); print(tag, seed, r['single_round'], {k: v for k, v in r.items() if 'posthoc' in k}, r['train_s'], flush=True)
