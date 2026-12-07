import os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
import sys, numpy as np
sys.path[:0] = [os.path.join(ROOT, "src")]
from qap import qap_cost, delta_full, delta_fast, rots
rng = np.random.default_rng(0)
for t in range(200):
    n = rng.integers(3, 12); A = rng.integers(0, 20, (n, n)); B = rng.integers(0, 20, (n, n))
    A, B = A.astype(np.int64), B.astype(np.int64)
    p = rng.permutation(n).astype(np.int64); r, s = sorted(rng.choice(n, 2, replace=False))
    q = p.copy(); q[r], q[s] = q[s], q[r]
    assert delta_full(A, B, p, r, s) == qap_cost(A, B, q) - qap_cost(A, B, p)
    u, v = sorted(rng.choice([k for k in range(n) if k not in (r, s)], 2, replace=False)) if n >= 4 else (None, None)
    if u is not None:
        old = delta_full(A, B, p, u, v); new = delta_fast(A, B, q, old, r, s, u, v)
        assert new == delta_full(A, B, q, u, v)
print("delta_full / delta_fast exact: 200/200")
z = np.load(os.path.join(ROOT, "data", "qaplib.npz"))
for nm, opt in [("nug12", 578), ("chr12a", 9552), ("had20", 6922)]:
    p, c, it = rots(z[nm + "_A"], z[nm + "_B"], seed=1, max_iter=1000 * z[nm + "_A"].shape[0])
    assert qap_cost(z[nm + "_A"], z[nm + "_B"], p) == c
    print(nm, "RoTS", c, "opt", opt, "iters", it)
