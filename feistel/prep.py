import os as _os; ANC_ROOT = _os.environ.get('ANC_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
"""export Alice weights and subkeys for the C streamer; check C output against torch. usage: prep.py SEED R KEYSEED"""
import sys, numpy as np, torch; sys.path.insert(0,f'{ANC_ROOT}'); sys.path.insert(0,f'{ANC_ROOT}/feistel')
import export, fe, anc, subprocess
s, r, ks = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
export.export_anc('aa', s, f'weights/aa_s{s}.bin')
g = torch.Generator().manual_seed(ks); k = (torch.randint(0, 2, (64,), generator=g).float()*2-1)[None]
fe.subkeys(k, r)[:, 0].numpy().astype(np.float32).tofile(f'feistel/sk_s{s}_r{r}_k{ks}.bin')
if len(sys.argv) > 4:
    n = 2000; c = subprocess.run(['feistel/fgen', f'weights/aa_s{s}.bin', f'feistel/sk_s{s}_r{r}_k{ks}.bin', str(r), '5', '1000', str(n)], capture_output=True).stdout
    cb = np.unpackbits(np.frombuffer(c, np.uint8)).reshape(n, 128)
    F = fe.load_F('trained', s); tb = (fe.feistel(F, anc.int_to_pm(np.arange(1000, 1000+n, dtype=np.uint64)), k.expand(n, 64), r) > 0).numpy()
    print('C vs torch: exact blocks', (cb == tb).all(1).mean(), 'bit agreement', (cb == tb).mean())
