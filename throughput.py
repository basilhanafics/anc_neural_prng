"""single-thread throughput (Mbit/s). Run when the CPU is otherwise idle."""
import subprocess, time, json, re, numpy as np, export
def nn(arch, w, n=1 << 22):
    t = time.time(); subprocess.run(['./nngen', arch, w, export.key_hex(7), '0', str(n)], stdout=subprocess.DEVNULL); return n*64/(time.time()-t)/1e6
def ossl(alg):
    out = subprocess.run(['openssl', 'speed', '-elapsed', '-seconds', '3', '-bytes', '16384', '-evp', alg], capture_output=True, text=True).stdout
    line = [l for l in out.splitlines() if l.lower().startswith(alg.split('-')[0].lower())][-1]
    return float(line.split()[-1].rstrip('k'))*1000*8/1e6
def npg(kind):
    bg = getattr(np.random, kind)(1); n = 1 << 25; t = time.time(); bg.random_raw(n); bits = n*(32 if kind == 'MT19937' else 64)
    return bits/(time.time()-t)/1e6
r = {'ANC (C, 1 thread)': nn('anc', 'weights/aa_s1.bin'), 'GAN-PRNG (C, 1 thread)': nn('gan', 'weights/gan_s1.bin'),
     'AES-128-CTR (OpenSSL)': ossl('aes-128-ctr'), 'ChaCha20 (OpenSSL)': ossl('chacha20'), 'MT19937 (NumPy)': npg('MT19937'), 'PCG64 (NumPy)': npg('PCG64')}
json.dump(r, open('results/throughput.json', 'w'), indent=1); print(r)
