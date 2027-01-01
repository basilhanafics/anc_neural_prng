"""The manuscript's test applied to Alice's real-valued output scaled to 0..255 through its empirical CDF,
which reproduces how a 0..255 sequence can be obtained from Alice's output (the manuscript does not state its scaling)."""
import torch, numpy as np, json, anc
from scipy import stats
def scaled_pass(A, trials=1000, seed=0):
    torch.manual_seed(seed)
    with torch.no_grad():
        cal = A(anc.rbits(8192), anc.rbits(8192)).numpy().ravel(); s = np.sort(cal)
        m, k = anc.rbits(trials*4), anc.rbits(1).repeat(trials*4, 1)          # one key, random messages (as in the manuscript)
        v = A(m, k).numpy().ravel()[:trials*256]
    b = (np.searchsorted(s, v)/len(s)*255.999).astype(int)
    ok = sum(stats.chi2.sf(((np.bincount(b[i*256:(i+1)*256], minlength=256)-1)**2).sum(), 255) > 0.05 for i in range(trials))
    return ok/trials
torch.manual_seed(5); un = anc.Net(128)
r = {'untrained network (CDF-scaled)': scaled_pass(un), 'ANC aa_s1 (CDF-scaled)': scaled_pass(anc.load('aa', 1)[0]),
     'ANC paper_s1 (CDF-scaled)': scaled_pass(anc.load('paper', 1)[0])}
json.dump(r, open('results/original_test_scaled.json', 'w'), indent=1); print(r)
