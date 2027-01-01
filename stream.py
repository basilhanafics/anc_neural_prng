"""stream generator output bits to stdout: python stream.py SPEC  (SPEC e.g. aes:1, anc:aa:1:7, gan:1:7)"""
import sys, gens, numpy as np
def make(spec):
    p = spec.split(':')
    if p[0] == 'aes': return gens.AESCTR(int(p[1]))
    if p[0] == 'chacha': return gens.ChaCha(int(p[1]))
    if p[0] in ('MT19937', 'PCG64'): return gens.NPGen(int(p[1]), p[0])
    if p[0] == 'lcg': return gens.LCGfast(int(p[1]))
    if p[0] == 'urandom': return gens.Urandom(0)
    if p[0] == 'anc': return gens.ANC(p[1], int(p[2]), int(p[3]))
    if p[0] == 'gan': return gens.GAN(int(p[1]), int(p[2]))
    if p[0] == 'deb':
        import debernardi; return debernardi.DebGen(int(p[1]), int(p[2]))
if __name__ == '__main__':
    g = make(sys.argv[1]); out = sys.stdout.buffer; st = 0; n = 1 << 18
    try:
        if isinstance(g, gens.NPGen):   # stream one continuous sequence from a single seed
            bg = getattr(np.random, g.kind)(g.seed)
            while True:
                if g.kind == 'MT19937': out.write(bg.random_raw(1 << 21).astype('>u4').tobytes())
                else: out.write(bg.random_raw(1 << 20).astype('>u8').tobytes())
        while True:
            out.write(np.packbits(g.blocks(st, n), axis=1).tobytes()); st += n
    except BrokenPipeError: pass
