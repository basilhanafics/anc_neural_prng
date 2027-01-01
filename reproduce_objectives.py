"""Part A driver: controlled comparison of training objectives (Sections 4.5 and 5.8-5.11 of the manuscript).
Trains every round function, measures rounds-to-pass, then builds statistics and figures.
Finished runs are skipped, so the script can be stopped and restarted (useful on Colab).
usage: python reproduce_objectives.py [--quick] [--workers N] [--smallcrush]"""
import os, sys, json, subprocess, argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
ap = argparse.ArgumentParser(); ap.add_argument('--quick', action='store_true', help='3 seeds per objective instead of 10/5')
ap.add_argument('--workers', type=int, default=os.cpu_count() or 2); ap.add_argument('--smallcrush', action='store_true')
a = ap.parse_args()
FD = 'results/feistel'; os.makedirs(FD, exist_ok=True); os.makedirs('models', exist_ok=True)
main_seeds = range(1, 4) if a.quick else range(1, 11); second_seeds = range(1, 4) if a.quick else range(1, 6)
jobs = []   # (train args, eval tag, seed)
for s in main_seeds:
    for v in ('R', 'D', 'A', 'AD', 'G', 'P', 'PD'): jobs.append((f'{v} {s} 6000 relu256', v, s))
for s in (range(1, 3) if a.quick else range(1, 6)): jobs.append((f'AS {s} 6000 relu256', 'AS', s))
for w in ('0', '0.5', '1', '2', '4'):
    for s in range(1, 4): jobs.append((f'DW {s} 6000 relu256 {w}', f'DW_w{w}', s))
for s in second_seeds:
    for v in ('R', 'D', 'A', 'AD', 'G', 'P'): jobs.append((f'{v} {s} 6000 tanh512', f'{v}_tanh512', s))
todo = [j for j in jobs if not os.path.exists(f'{FD}/rounds_{j[1]}_s{j[2]}.json')]
print(f'{len(jobs)} runs in total, {len(jobs) - len(todo)} already done, {len(todo)} to run with {a.workers} workers', flush=True)
def run(j):
    targs, tag, seed = j
    with open(f'{FD}/log_{tag}_s{seed}.txt', 'w') as log:
        if not os.path.exists(f'{FD}/rf_{tag}_s{seed}.json'):
            subprocess.run([sys.executable, '-W', 'ignore', 'feistel/rf_train.py', *targs.split()], stdout=log, stderr=subprocess.STDOUT, check=True)
        subprocess.run([sys.executable, '-W', 'ignore', 'feistel/rf_eval.py', tag, str(seed)], stdout=log, stderr=subprocess.STDOUT, check=True)
    return json.load(open(f'{FD}/rounds_{tag}_s{seed}.json'))['rounds_to_pass']
with ThreadPoolExecutor(a.workers) as ex:
    fut = {ex.submit(run, j): j for j in todo}
    for i, f in enumerate(as_completed(fut), 1):
        j = fut[f]
        try: print(f'[{i}/{len(todo)}] {j[1]} seed {j[2]}: rounds to pass = {f.result()}', flush=True)
        except Exception as e: print(f'[{i}/{len(todo)}] {j[1]} seed {j[2]} FAILED ({e}); see {FD}/log_{j[1]}_s{j[2]}.txt', flush=True)
subprocess.run([sys.executable, 'feistel/stats.py'], check=True)
subprocess.run([sys.executable, 'feistel/holm.py'], check=True)
subprocess.run([sys.executable, 'feistel/figs_objectives.py'], check=True)
if a.smallcrush:   # needs ./tu built against TestU01; about 2 CPU-hours per generator
    sc = [(k, s) for k in ('rf_D', 'rf_G', 'rf_A') for s in (1, 2, 3) if not os.path.exists(f'{FD}/smallcrush_{k}_s{s}_r32.txt') or 'Summary' not in open(f'{FD}/smallcrush_{k}_s{s}_r32.txt').read()]
    print(f'SmallCrush on {len(sc)} generators', flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda ks: subprocess.run(['bash', 'feistel/sc.sh', ks[0], str(ks[1]), '32']), sc))
