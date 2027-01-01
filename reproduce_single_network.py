"""Part B driver: single-network ANC generators, baselines and the reproduced published generators
(Sections 4.1-4.4 and 5.1-5.7 of the manuscript). Finished steps are skipped, so the script can be restarted.
usage: python reproduce_single_network.py [--workers N] [--batteries]
--batteries needs ./tu built against TestU01 and ./nngen (gcc -O3 -o nngen nngen.c -lm); it adds many CPU-hours."""
import os, sys, json, glob, subprocess, argparse
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=os.cpu_count() or 2); ap.add_argument('--batteries', action='store_true')
a = ap.parse_args()
for d in ('models', 'logs', 'results/model', 'results/nextblock', 'results/kr50', 'results/keyrec', 'results/extraction', 'results/deb', 'results/lstm', 'results/battery'): os.makedirs(d, exist_ok=True)
PY = [sys.executable, '-W', 'ignore']
def sh(cmd, log):
    with open(f'logs/{log}', 'a') as f: return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, shell=isinstance(cmd, str)).returncode
def phase(name, tasks):   # tasks: list of (done_file, cmd, log)
    todo = [t for t in tasks if not os.path.exists(t[0])]
    print(f'== {name}: {len(tasks) - len(todo)} done, {len(todo)} to run', flush=True)
    with ThreadPoolExecutor(a.workers) as ex: list(ex.map(lambda t: sh(t[1], t[2]), todo))
def converged(tag, seeds):
    return [s for s in seeds if os.path.exists(f'results/model/{tag}_s{s}.json') and json.load(open(f'results/model/{tag}_s{s}.json')).get('converged')]
# 1. train the ANC objective (10 seeds), the Bob-only ablation ('paper', 5 seeds) and the simplified GAN baseline (3 seeds)
train = [('aa', s, 12000) for s in range(1, 11)] + [('paper', s, 12000) for s in range(1, 6)] + [('gan', s, 10000) for s in range(1, 4)]
phase('training', [(f'models/{t}_s{s}.pt', PY + ['anc.py', t, str(s), str(n)], f'{t}_s{s}.txt') for t, s, n in train])
phase('evaluation', [(f'results/model/{t}_s{s}.json', PY + ['evaluate.py', 'model', t, str(s)], 'eval.txt') for t, s, n in train])
# 2. hardened objective, fine-tuned from the converged ANC seeds
C = converged('aa', range(1, 11)); print('converged ANC seeds:', C, flush=True)
hard = [(f'hard{l}', s) for l in ('1', '4') for s in C] + [('hard0.25', s) for s in C[:2]]
phase('hardening', [(f'models/{t}_s{s}.pt', PY + ['anc.py', t, str(s), '4000'], f'{t}_s{s}.txt') for t, s in hard])
phase('hardened evaluation', [(f'results/model/{t}_s{s}.json', PY + ['evaluate.py', 'model', t, str(s)], 'eval.txt') for t, s in hard])
Pc = converged('paper', range(1, 6))
neural = [('aa', s) for s in C] + hard + [('paper', s) for s in Pc]
# 3. learned next-block attack (baselines, every converged or fine-tuned model, simplified GAN)
nb = [f'{g}:0' for g in ('lcg', 'aes', 'chacha', 'MT19937', 'PCG64', 'urandom')] + [f'anc:{t}:{s}' for t, s in neural] + ['gan:1']
phase('next-block attack', [(f"results/nextblock/{spec.replace(':', '_')}.json", PY + ['evaluate.py', 'nextblock', spec, '100'], 'nextblock.txt') for spec in nb])
# 4. white-box key recovery (40 targets per model), scaling and landscape, extraction rules
phase('key recovery', [(f'results/kr50/{t}_s{s}.json', PY + ['kr50.py', t, str(s)], 'kr50.txt') for t, s in neural + [('gan', s) for s in (1, 2, 3)]])
rep = [('aa', C[0]), ('aa', C[1]), ('hard1', C[0]), ('hard1', C[1]), ('hard4', C[0]), ('hard4', C[1])]
phase('key-recovery scaling', [(f'results/keyrec/{t}_s{s}.json', PY + ['keyrec_analysis.py', t, str(s)], 'keyrec.txt') for t, s in rep])
phase('extraction rules', [(f'results/extraction/{t}_s{s}.json', PY + ['extraction.py', t, str(s)], 'extraction.txt') for t, s in (('aa', C[0]), ('hard1', C[0]), ('hard4', C[0]), ('paper', Pc[0]))])
# 5. reproduced published generators and Proposition 2
phase('De Bernardi reproduction', [('models/deb_s1.pt', PY + ['debernardi.py', '1', '50000'], 'deb_s1.txt')])
phase('LSTM reproduction', [(f'models/lstmgen_s{s}.pt', PY + ['lstm_prng.py', str(s)], f'lstm_s{s}.txt') for s in (1, 2, 3)])
phase('attacks on reproductions', [('results/deb/deb_s1.json', PY + ['deb_attacks.py', '1'], 'deb_attacks.txt')] + [(f'results/lstm/lstm_s{s}.json', PY + ['lstm_tests.py', str(s)], 'lstm_tests.txt') for s in (1, 2, 3)])
phase('Proposition 2', [('results/prop2.json', PY + ['prop2.py'], 'prop2.txt')]); sh(PY + ['prop2b.py'], 'prop2.txt')
phase('throughput', [('results/throughput.json', PY + ['throughput.py'], 'throughput.txt')])
# 6. optional TestU01 batteries
if a.batteries:
    cls = [('AES-128-CTR', 'aes:11'), ('ChaCha20', 'chacha:11'), ('MT19937', 'MT19937:11'), ('PCG64', 'PCG64:11'), ('LCG-32', 'lcg:11'), ('OS urandom', 'urandom:0')]
    tasks = [(f"results/battery/{l.replace('-', '_').replace(' ', '_')}.json", PY[:1] + ['battery.py', l, f'{sys.executable} stream.py {s}'], 'battery.txt') for l, s in cls]
    for t, s in [('aa', C[0]), ('paper', Pc[0]), ('hard0.25', C[0]), ('hard1', C[0]), ('hard4', C[0])]:
        tasks.append((f'results/battery/{t}_s{s}.json', f'{sys.executable} export.py {t} {s} weights/{t}_s{s}.bin && {sys.executable} battery.py {t}_s{s} "./nngen anc weights/{t}_s{s}.bin $({sys.executable} -c "import export;print(export.key_hex(7))") 0"', 'battery.txt'))
    tasks.append(('results/battery/gan_s1.json', f'{sys.executable} export.py gan 1 weights/gan_s1.bin && {sys.executable} battery.py gan_s1 "./nngen gan weights/gan_s1.bin $({sys.executable} -c "import export;print(export.key_hex(7))") 0"', 'battery.txt'))
    tasks.append(('results/battery/deb_s1.json', PY[:1] + ['-c', "import battery,json; json.dump([battery.run('" + sys.executable + " stream.py deb:1:7', b, 'deb_s1') for b in ('small','alphabit')], open('results/battery/deb_s1.json','w'), indent=1)"], 'battery.txt'))
    phase('TestU01 batteries', tasks)
# 7. tables and figures
sh(PY + ['results_v3.py'], 'summary.txt'); sh(PY + ['summarize.py'], 'summary.txt')
print('done: results/summary.json, results/v3_summary.json and figs/ updated', flush=True)
