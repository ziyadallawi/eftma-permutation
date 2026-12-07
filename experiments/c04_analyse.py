import os, glob, itertools, pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare
here = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(here, "..", "data")
d = pd.concat([pd.read_csv(f) for f in ([os.path.join(here, "..", "results", "c04_rq23.csv")] if os.path.exists(os.path.join(here, "..", "results", "c04_rq23.csv")) else glob.glob(os.path.join(here, "..", "results", "c04_rq23_w*.csv")))])
bks = pd.concat([pd.read_csv(os.path.join(D, "bks", f)).set_index("Name").UB for f in ("Taillard_UB_v13.csv", "VFRsmall_UB_v13.csv")]
                + [pd.read_csv(os.path.join(D, "qaplib_check.csv")).set_index("name").sln_cost])
d["rpd"] = 100 * (d.cost - d.inst.map(bks)) / d.inst.map(bks)
for prob, g in d.groupby("problem"):
    t = g.groupby(["inst", "config"]).rpd.mean().unstack().dropna()
    print(f"\n== {prob}: {len(t)} instances, runs per cell >= {g.groupby(['inst','config']).run.nunique().min()} ==")
    print("mean ARPD %:", t.mean().round(3).to_dict()); print("mean rank:", t.rank(axis=1).mean().round(2).to_dict())
    if t.shape[1] > 2: print("Friedman p = %.2e" % friedmanchisquare(*[t[c] for c in t]).pvalue)
    for a, b in itertools.combinations(t.columns, 2):
        x = t[a] - t[b]; p = wilcoxon(t[a], t[b]).pvalue if (x != 0).any() else 1.0
        print(f"  {a} vs {b}: better {(x < 0).sum()} / worse {(x > 0).sum()}  p = {p:.2e}")
