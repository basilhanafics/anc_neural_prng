import os as _os; ANC_ROOT = _os.environ.get('ANC_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
"""Rounds needed by each trained round function to pass the consecutive-counter differential/bias test.
pass(r): max flip z <= 4.5, max bias z <= 4.5, |mean HD z| <= 4 (n = 2^16 counter pairs, 128 output bits); rounds_to_pass = first r
from which every later round up to RMAX also passes."""
import sys, json; sys.path.insert(0, f'{ANC_ROOT}/feistel'); import diff, torch
torch.set_num_threads(1)
var, seed, rmax = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 100
res = diff.run(f'rf_{var}', seed, rmax=rmax, n=1 << 16)
ok = {r: (v['flip_max_z'] <= 4.5 and v['bias_max_z'] <= 4.5 and abs(v['mean_hd_z']) <= 4) for r, v in res.items()}
rp = next((r for r in sorted(ok) if all(ok[q] for q in ok if q >= r)), None)
json.dump(dict(var=var, seed=seed, rounds_to_pass=rp, per_round=res), open(f'{ANC_ROOT}/results/feistel/rounds_{var}_s{seed}.json', 'w'), indent=1)
print(var, seed, 'rounds_to_pass', rp, ' '.join(f"r{r}:b{res[r]['bias_max_z']:.0f}/f{res[r]['flip_max_z']:.0f}" for r in (8, 16, 24, 32, 40, 48, 64, 80, 96) if r <= rmax), flush=True)
