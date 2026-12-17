"""Analysis of C07 as fixed in c07_PLAN.md."""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
here = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(here, "..", "results", "c07_adaptive_n0.csv"))
bks = {}
for f in ("Taillard_UB_v13.csv", "VFRsmall_UB_v13.csv"):
    b = pd.read_csv(os.path.join(here, "..", "data", "bks", f))
    bks.update(b.set_index("Name").UB.to_dict())
q = pd.read_csv(os.path.join(here, "..", "data", "qaplib_check.csv")).set_index("name")
qb = q.sln_cost.fillna(q.computed).to_dict()
def ref(r):
    return qb[r.inst] if r.problem == "qap" else bks[r.inst]
d["rpd"] = 100 * (d.cost - d.apply(ref, axis=1)) / d.apply(ref, axis=1)
for prob, main in (("pfsp", "EFTMA-A(0.05)"), ("qap", "EFTMA-A(0.05)")):
    x = d[d.problem == prob]
    m = x.groupby(["inst", "config"]).rpd.mean().unstack()
    print(f"\n=== {prob.upper()}: {m.shape[0]} instances, runs per cell >= {x.groupby(['inst','config']).size().min()}")
    print("ARPD:", m.mean().sort_values().round(3).to_dict())
    print("mean rank:", m.rank(axis=1).mean().sort_values().round(2).to_dict())
    for c in m.columns:
        if c == main: continue
        diff = m[main] - m[c]
        w, l = int((diff < -1e-12).sum()), int((diff > 1e-12).sum())
        p = wilcoxon(m[main], m[c]).pvalue if (w + l) > 0 else 1.0
        print(f"  {main} vs {c:14s} better {w:2d} / equal {len(diff)-w-l:2d} / worse {l:2d}  p = {p:.3g}")
    if prob == "pfsp":
        n0 = x[x.config.str.startswith("EFTMA-A")].groupby(["n", "config"]).n0.median().unstack()
        print("median N0 by n:\n", n0.to_string())
        sz = x.copy(); sz["grp"] = np.where(sz.n >= 100, "n>=100", "n<100")
        print(sz.groupby(["grp", "config"]).rpd.mean().unstack().round(3).to_string())
