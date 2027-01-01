"""Uniform interface: gen.blocks(start, n) -> (n,64) uint8 bits. All generators are keyed/seeded."""
import numpy as np, torch, os
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
import anc, gan
def _bytes_to_blocks(b): return np.unpackbits(np.frombuffer(b, np.uint8).reshape(-1, 8), axis=1)
class AESCTR:
    name = 'AES-128-CTR'
    def __init__(s, seed): s.key = np.random.default_rng(seed).bytes(16)
    def blocks(s, start, n):   # 64-bit output blocks, counter advanced per 128-bit AES block
        b0 = start//2; nb = (start+n+1)//2 - b0 + 1
        e = Cipher(algorithms.AES(s.key), modes.CTR(int(b0).to_bytes(16, 'big'))).encryptor()
        out = _bytes_to_blocks(e.update(bytes(16*nb)))
        o = start - 2*b0; return out[o:o+n]
class ChaCha:
    name = 'ChaCha20'
    def __init__(s, seed): s.key = np.random.default_rng(seed).bytes(32)
    def blocks(s, start, n):   # ChaCha block = 64 bytes = 8 output blocks
        b0 = start//8; nb = (start+n)//8 - b0 + 1
        nonce = (int(b0) & 0xffffffff).to_bytes(4, 'little') + (int(b0) >> 32).to_bytes(12, 'little')
        e = Cipher(algorithms.ChaCha20(s.key, nonce), None).encryptor()
        out = _bytes_to_blocks(e.update(bytes(64*nb))); o = start - 8*b0; return out[o:o+n]
class NPGen:
    """numpy MT19937 (two raw 32-bit outputs per block) and PCG64 (one raw 64-bit output per block)"""
    def __init__(s, seed, kind): s.name = kind; s.seed, s.kind = seed, kind; s.cache = None
    def blocks(s, start, n):
        need = start + n
        if s.cache is None or len(s.cache) < need:
            bg = getattr(np.random, s.kind)(s.seed); m = max(need, 1<<20)
            if s.kind == 'MT19937':
                r = bg.random_raw(2*m).astype(np.uint64); s.cache = (r[0::2] << np.uint64(32)) | r[1::2]
            else: s.cache = bg.random_raw(m).astype(np.uint64)
        return np.unpackbits(s.cache[start:start+n].astype('>u8').view(np.uint8).reshape(-1, 8), axis=1)
class LCG:
    """positive control: 32-bit LCG (Numerical Recipes constants), two 32-bit outputs per block. Known to be weak."""
    name = 'LCG-32'
    def __init__(s, seed): s.x0 = np.uint64(np.random.default_rng(seed).integers(0, 2**32))
    def blocks(s, start, n):
        a, c, M = 1664525, 1013904223, 2**32
        # jump to position 2*start
        A, C = 1, 0; aa, cc = a, c; k = 2*start
        while k:
            if k & 1: A, C = (A*aa) % M, (C*aa + cc) % M
            aa, cc = (aa*aa) % M, (cc*aa + cc) % M; k >>= 1
        x = (A*int(s.x0) + C) % M; out = np.empty(2*n, np.uint64)
        for i in range(2*n): x = (a*x + c) % M; out[i] = x
        w = (out[0::2] << np.uint64(32)) | out[1::2]
        return np.unpackbits(w.astype('>u8').view(np.uint8).reshape(-1, 8), axis=1)
class LCGfast(LCG):
    def blocks(s, start, n):   # vectorised via numpy uint64 modular arithmetic
        a, c, M = 1664525, 1013904223, 2**32
        A, C = 1, 0; aa, cc = a, c; k = 2*start
        while k:
            if k & 1: A, C = (A*aa) % M, (C*aa + cc) % M
            aa, cc = (aa*aa) % M, (cc*aa + cc) % M; k >>= 1
        x0 = (A*int(s.x0) + C) % M
        # precompute multipliers for 2n steps in chunks
        out = np.empty(2*n, np.uint64); x = x0; m = np.uint64(M-1)
        chunk = 4096; As = np.empty(chunk, np.uint64); Cs = np.empty(chunk, np.uint64); A1, C1 = 1, 0
        for i in range(chunk): A1, C1 = (A1*a) % M, (C1*a + c) % M; As[i], Cs[i] = A1, C1
        for st in range(0, 2*n, chunk):
            L = min(chunk, 2*n-st); out[st:st+L] = (As[:L]*np.uint64(x) + Cs[:L]) & m; x = int(out[st+L-1])
        w = (out[0::2] << np.uint64(32)) | out[1::2]
        return np.unpackbits(w.astype('>u8').view(np.uint8).reshape(-1, 8), axis=1)
class Urandom:
    name = 'OS urandom (reference)'
    def __init__(s, seed): pass
    def blocks(s, start, n): return _bytes_to_blocks(os.urandom(8*n))
class ANC:
    def __init__(s, variant, mseed, key_seed):
        s.name = {'aa':'ANC (Abadi-Andersen objective)','paper':'ANC (objective as in manuscript)'}.get(variant, f'ANC-Hardened (lambda={variant[4:]})')
        A, _, _ = anc.load(variant, mseed); g = torch.Generator().manual_seed(key_seed)
        s.key = torch.randint(0, 2, (N,), generator=g).float()*2-1; s.g = anc.ANCGen(A, s.key); s.A = A
    def blocks(s, start, n):
        out = []
        for st in range(start, start+n, 1<<16): out.append(s.g.blocks(st, min(1<<16, start+n-st)))
        return np.concatenate(out)
N = 64
class GAN:
    name = 'GAN-PRNG (De Bernardi-style)'
    def __init__(s, mseed, key_seed):
        s.G = gan.load(mseed); g = torch.Generator().manual_seed(key_seed); s.key = torch.randint(0, 2, (N,), generator=g).float()*2-1
    @torch.no_grad()
    def blocks(s, start, n):
        out = []
        for st in range(start, start+n, 1<<16):
            m = min(1<<16, start+n-st); x = anc.int_to_pm(np.arange(st, st+m, dtype=np.uint64))
            out.append((s.G(x, s.key.expand(m, N)) > 0).numpy().astype(np.uint8))
        return np.concatenate(out)
