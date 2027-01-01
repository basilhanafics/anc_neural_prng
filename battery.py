"""run TestU01 SmallCrush, Rabbit(2^30 bits), Alphabit(2^30 bits) on a stream command; parse failures"""
import subprocess, sys, json, re, time, os
def run(stream_cmd, battery, label, nbits=2**30):
    cmd = f"{stream_cmd} | ./tu {battery} '{label}' {nbits}"
    t = time.time(); out = subprocess.run(['bash','-c',cmd], capture_output=True, text=True).stdout
    m = re.search(r'Number of statistics:\s+(\d+)', out); nstat = int(m.group(1)) if m else None
    fails = []
    if 'gave p-values outside' in out:
        sec = out.split('gave p-values outside')[1]
        for line in sec.splitlines()[1:]:
            if 'All other tests were passed' in line: break
            line = line.strip()
            if re.match(r'^\d+\s', line): fails.append(line)
    os.makedirs('results/battery/raw', exist_ok=True)
    open(f"results/battery/raw/{re.sub('[^A-Za-z0-9]+','_',label)}_{battery}.txt", 'w').write(out)
    return dict(label=label, battery=battery, n_stats=nstat, n_fail=len(fails), fails=fails, seconds=round(time.time()-t), all_passed='All tests were passed' in out)
if __name__ == '__main__':
    label, stream_cmd = sys.argv[1], sys.argv[2]
    full = not (label.startswith('paper') or label.startswith('gan') or label.startswith('hard1_') or label.startswith('hard0.25'))
    res = [run(stream_cmd, b, label) for b in (('small', 'rabbit', 'alphabit') if full else ('alphabit',))]
    os.makedirs('results/battery', exist_ok=True)
    json.dump(res, open(f"results/battery/{re.sub('[^A-Za-z0-9]+','_',label)}.json", 'w'), indent=1)
    for r in res: print(label, r['battery'], 'stats', r['n_stats'], 'fail', r['n_fail'], r['seconds'], 's', r['fails'][:6])
