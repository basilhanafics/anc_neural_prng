"""Evaluation driver. usage:
  python evaluate.py model TAG SEED      -> results/model/TAG_sSEED.json  (Bob/Eve/post-hoc Eve/diffusion/key recovery)
  python evaluate.py nextblock SPEC      -> results/nextblock/SPEC.json  (learned next-block attacks)"""
import sys, json, os, torch, numpy as np, anc, gan, gens, attacks
torch.set_num_threads(1)
def bob_eve(A, B, E, n=20000, noise=0.05, seed=0):
    torch.manual_seed(seed); m, k = anc.rbits(n), anc.rbits(n)
    with torch.no_grad():
        c = A(m, k) + noise*torch.randn(n, anc.N)
        return float(((B(c, k) > 0) == (m > 0)).float().mean()), float(((E(c) > 0) == (m > 0)).float().mean())
def model_eval(tag, seed):
    os.makedirs('results/model', exist_ok=True); r = dict(tag=tag, seed=seed)
    if tag == 'gan':
        G = gan.load(seed); r['train_log_last'] = json.load(open(f'models/gan_s{seed}_log.json'))[-1]
        r['diffusion'] = attacks.diffusion(G); r['key_recovery'] = attacks.key_recovery(G)
    else:
        A, B, E = anc.load(tag, seed); r['train_log_last'] = json.load(open(f'models/{tag}_s{seed}_log.json'))[-1]
        r['bob_acc'], r['eve_cotrained_acc'] = bob_eve(A, B, E)
        r['converged'] = r['bob_acc'] >= 0.90
        r['diffusion'] = attacks.diffusion(A)
        if r['converged'] or tag == 'paper' or tag.startswith('hard'):
            r['eve_posthoc_acc'] = attacks.posthoc_eve(A, steps=3000)
            r['key_recovery'] = attacks.key_recovery(A)
    json.dump(r, open(f'results/model/{tag}_s{seed}.json', 'w'), indent=1); print(json.dumps({k: v for k, v in r.items() if k != 'key_recovery'}))
def make(spec):
    p = spec.split(':')
    if p[0] == 'aes': return lambda k: gens.AESCTR(k)
    if p[0] == 'chacha': return lambda k: gens.ChaCha(k)
    if p[0] in ('MT19937', 'PCG64'): return lambda k: gens.NPGen(k, p[0])
    if p[0] == 'lcg': return lambda k: gens.LCGfast(k)
    if p[0] == 'urandom': return lambda k: gens.Urandom(k)
    if p[0] == 'anc':
        A, _, _ = anc.load(p[1], int(p[2]))
        def mk(k):
            g = gens.ANC.__new__(gens.ANC); gg = torch.Generator().manual_seed(k)
            g.key = torch.randint(0, 2, (64,), generator=gg).float()*2-1; g.g = anc.ANCGen(A, g.key); g.A = A; return g
        return mk
    if p[0] == 'gan':
        G = gan.load(int(p[1]))
        def mk(k):
            g = gens.GAN.__new__(gens.GAN); gg = torch.Generator().manual_seed(k); g.G = G
            g.key = torch.randint(0, 2, (64,), generator=gg).float()*2-1; return g
        return mk
if __name__ == '__main__':
    if sys.argv[1] == 'model': model_eval(sys.argv[2], int(sys.argv[3]))
    else:
        spec = sys.argv[2]; os.makedirs('results/nextblock', exist_ok=True)
        r = attacks.next_block_attack(make(spec), budget_s=int(sys.argv[3]) if len(sys.argv) > 3 else 150)
        r['spec'] = spec; json.dump(r, open(f"results/nextblock/{spec.replace(':','_')}.json", 'w'), indent=1); print(spec, json.dumps(r))
