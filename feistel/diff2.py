import os as _os; ANC_ROOT = _os.environ.get('ANC_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import sys, json; sys.path.insert(0, f'{ANC_ROOT}/feistel'); import diff
out = {}
for kind, s in (('trained', 1), ('trained', 4), ('trained', 8), ('untrainedL', 1)):
    res = diff.run(kind, s, rmax=128, n=1 << 16); out[f'{kind}_s{s}'] = res
    print(kind, s, ' '.join(f"r{r}:z{res[r]['flip_max_z']:.0f}/hd{res[r]['mean_hd_z']:.0f}/b{res[r]['bias_max_z']:.0f}" for r in (48, 64, 80, 96, 112, 128)), flush=True)
json.dump(out, open(f'{ANC_ROOT}/results/feistel/differential_128.json', 'w'), indent=1)
