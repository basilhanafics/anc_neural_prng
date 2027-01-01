import os as _os; ANC_ROOT = _os.environ.get('ANC_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, json, numpy as np, torch; sys.path.insert(0, f'{ANC_ROOT}'); sys.path.insert(0, f'{ANC_ROOT}/feistel')
import fe, attacks
torch.set_num_threads(1); out = {}
for r in (int(a) for a in sys.argv[1:]):
    F = fe.load_F('trained', 4)
    res = attacks.next_block_attack(lambda ks: fe.Gen(F, r, ks), n_train=128, n_test=32, per_key=400, ctx=4, epochs=4, seed=0, budget_s=120)
    out[r] = res; print(r, {k: (np.round(v, 4).tolist() if not isinstance(v, (int, float)) else round(v, 4)) for k, v in res.items()}, flush=True)
json.dump(out, open(f'{ANC_ROOT}/results/feistel/nextblock.json', 'w'), indent=1, default=float)
