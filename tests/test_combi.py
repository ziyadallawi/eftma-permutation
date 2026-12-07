import os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
import sys, numpy as np
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "scripts")]
from combi_eftma import lehmer_decode, lehmer_encode, rk_encode, eftma_perm, qap_2swap_ls
from pfsp import makespan
from qap import qap_cost
import taillard_instances as T
rng = np.random.default_rng(0)
for _ in range(500):
    n = rng.integers(1, 40); p = rng.permutation(n)
    assert (lehmer_decode(lehmer_encode(p)) == p).all()
    x = rng.random(n); assert (np.argsort(rk_encode(p, x), kind="mergesort") == p).all()
    y = rng.random(n); q = lehmer_decode(y); assert sorted(q) == list(range(n))
print("encode/decode round trips: 500/500")
I = {nm: P for nm, n, m, P in T.instances()}
P = I["Ta001"]
for dec, ls, lam in [("rk",0,0),("lehmer",0,0),("neh",0,0),("rk",1,0),("rk",1,1),("lehmer",1,1)]:
    perm, c = eftma_perm("pfsp", P, 20, 3.0, seed=1, decoder=dec, ls=bool(ls), lamarck=bool(lam))
    assert makespan(P, perm) == c
    print(f"Ta001 dec={dec:6s} ls={ls} lamarck={lam}: Cmax={c} (BKS 1278)")
if not os.path.exists(os.path.join(ROOT, "data", "qaplib.npz")):
    print("data/qaplib.npz not found: QAP checks skipped")
    raise SystemExit(0)
z = np.load(os.path.join(ROOT, "data", "qaplib.npz")); A, B = z["nug12_A"], z["nug12_B"]
for dec, ls in [("rk",0),("lehmer",0),("rk",1)]:
    perm, c = eftma_perm("qap", (A, B), 12, 2.0, seed=1, decoder=dec, ls=bool(ls))
    assert qap_cost(A, B, perm) == c
    print(f"nug12 dec={dec} ls={ls}: cost={c} (opt 578)")
