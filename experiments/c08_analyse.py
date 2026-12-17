"""Analysis of C08 as fixed in c08_PLAN.md (FTMA on the PFSP from C07)."""
import os
import pandas as pd
from scipy.stats import wilcoxon
here = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(here, "..", "results")
a = pd.read_csv(os.path.join(R, "c08_equal_pop.csv"))
b = pd.read_csv(os.path.join(R, "c07_adaptive_n0.csv"))
d = pd.concat([a, b[(b.problem == "pfsp") & b.config.isin(["FTMA", "BRKGA", "EFTMA"])],
               b[(b.problem == "qap") & b.config.isin(["BRKGA", "EFTMA"])]])
bks = {}
for f in ("Taillard_UB_v13.csv", "VFRsmall_UB_v13.csv"):
    bks.update(pd.read_csv(os.path.join(here, "..", "data", "bks", f)).set_index("Name").UB.to_dict())
q = pd.read_csv(os.path.join(here, "..", "data", "qaplib_check.csv")).set_index("name")
bks.update(q.sln_cost.fillna(q.computed).to_dict())
d["rpd"] = 100 * (d.cost - d.inst.map(bks)) / d.inst.map(bks)
for prob in ("pfsp", "qap"):
    m = d[d.problem == prob].groupby(["inst", "config"]).rpd.mean().unstack()
    print(f"\n=== {prob.upper()} ({m.shape[0]} instances)")
    print("ARPD:", m.mean().sort_values().round(3).to_dict())
    print("mean rank:", m.rank(axis=1).mean().sort_values().round(2).to_dict())
    for x, y in (("EFTMA-50", "FTMA"), ("EFTMA-50L", "FTMA"), ("EFTMA-50", "EFTMA"), ("EFTMA-50", "BRKGA"), ("EFTMA-50L", "BRKGA")):
        diff = m[x] - m[y]; w, l = int((diff < -1e-12).sum()), int((diff > 1e-12).sum())
        p = wilcoxon(m[x], m[y]).pvalue if w + l else 1.0
        print(f"  {x:10s} vs {y:6s} better {w:2d} / equal {len(diff)-w-l:2d} / worse {l:2d}  p = {p:.3g}")
    if prob == "pfsp":
        g = d[d.problem == prob].assign(grp=lambda z: (z.n >= 100).map({True: "n>=100", False: "n<100"}))
        print(g.groupby(["grp", "config"]).rpd.mean().unstack().round(3).to_string())
