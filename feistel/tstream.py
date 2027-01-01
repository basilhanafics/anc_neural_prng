import os as _os; ANC_ROOT = _os.environ.get('ANC_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
"""stream the ANC-Feistel / neural-Feistel generator to stdout (16 bytes per counter). usage: tstream.py KIND SEED ROUNDS KEYSEED [THREADS]"""
import sys, numpy as np, torch; sys.path.insert(0, f'{ANC_ROOT}/feistel'); sys.path.insert(0, f'{ANC_ROOT}')
import fe, anc
kind, seed, r, ks = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); torch.set_num_threads(int(sys.argv[5]) if len(sys.argv) > 5 else 2)
F = fe.load_F(kind, seed); g = torch.Generator().manual_seed(ks); k = (torch.randint(0, 2, (64,), generator=g).float()*2-1)[None]
b = 32768; c = 0; out = sys.stdout.buffer
try:
    while True:
        x = anc.int_to_pm(np.arange(c, c+b, dtype=np.uint64)); y = (fe.feistel(F, x, k.expand(b, 64), r) > 0).numpy().astype(np.uint8)
        out.write(np.packbits(y, axis=1).tobytes()); c += b
except BrokenPipeError: pass
