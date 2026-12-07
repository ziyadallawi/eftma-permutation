import os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
import sys, numpy as np, pandas as pd
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
from pfsp import makespan, best_insertion, neh, insertion_ls, _seed
import taillard_instances as T
rng = np.random.default_rng(0)
# 1) Taillard acceleration == brute force on random partial sequences
for trial in range(300):
    m, n = rng.integers(1, 8), rng.integers(1, 15)
    P = rng.integers(1, 100, (m, n)).astype(np.int64)
    L = rng.integers(0, n)
    seq = rng.permutation(n).astype(np.int64)
    job = seq[L]; part = seq[:L].copy()
    brute = [makespan(P, np.insert(part, k, job)) for k in range(L + 1)]
    pos, c = best_insertion(P, np.concatenate([part, [0]]).astype(np.int64), L, job)
    assert c == min(brute) and pos == int(np.argmin(brute)), (trial, pos, c, brute)
print("best_insertion == brute force: 300/300")
# 2) BKS makespans via makespan()
B = pd.read_csv(os.path.join(ROOT, "data", "bks/Taillard_UB_v13.csv")).set_index("Name")
ok = sum(makespan(P, np.array([int(x)-1 for x in B.loc[nm].Permutation.split()], np.int64)) == B.loc[nm].UB
         for nm, n, m, P in T.instances())
print("BKS check:", ok, "/120")
# 3) NEH values on first instances + LS never worsens
for nm, n, m, P in list(T.instances())[:3]:
    s, c = neh(P); assert makespan(P, s) == c and sorted(s) == list(range(n))
    _seed(1); s2, c2 = insertion_ls(P, s.copy(), c); assert c2 <= c and makespan(P, s2) == c2
    print(nm, "NEH", c, "NEH+LS", c2, "BKS", B.loc[nm].UB)
