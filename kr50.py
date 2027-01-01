import sys, json, os, numpy as np, torch, anc, gan, attacks
torch.set_num_threads(1)
tag, sd = sys.argv[1], int(sys.argv[2])
A = gan.load(sd) if tag == 'gan' else anc.load(tag, sd)[0]
r = attacks.key_recovery(A, n_targets=40, n_obs=(32,), restarts=12, steps=400, seed=100)
os.makedirs('results/kr50', exist_ok=True); json.dump(r, open(f'results/kr50/{tag}_s{sd}.json', 'w'))
print(tag, sd, {k: round(float(np.mean(v)), 4) for k, v in r[32].items()}, flush=True)
