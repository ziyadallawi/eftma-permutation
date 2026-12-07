import os, glob, itertools, pandas as pd, numpy as np
from scipy.stats import wilcoxon, friedmanchisquare
here = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(here, "..", "data")
d = pd.concat([pd.read_csv(f) for f in ([os.path.join(here, "..", "results", "c03_rq1_runs012.csv")] if os.path.exists(os.path.join(here, "..", "results", "c03_rq1_runs012.csv")) else glob.glob(os.path.join(here, "..", "results", "c03_rq1_w*.csv")))])
bks = pd.concat([pd.read_csv(os.path.join(D, "bks", f)).set_index("Name").UB for f in ("Taillard_UB_v13.csv", "VFRsmall_UB_v13.csv")])
bks = pd.concat([bks, pd.read_csv(os.path.join(D, "qaplib_check.csv")).set_index("name").sln_cost])
d["rpd"] = 100 * (d.cost - d.inst.map(bks)) / d.inst.map(bks)
for prob, g in d.groupby("problem"):
    t = g.groupby(["inst", "decoder"]).rpd.mean().unstack()
    n_runs = g.groupby(["inst", "decoder"]).run.nunique().unstack().min().min()
    t = t.dropna()
    print(f"\n== {prob}: {len(t)} instances complete, >= {n_runs} runs each ==")
    print("mean ARPD %:", t.mean().round(3).to_dict(), "| mean rank:", t.rank(axis=1).mean().round(2).to_dict())
    if t.shape[1] > 2 and len(t) > 3:
        print("Friedman p = %.2e" % friedmanchisquare(*[t[c] for c in t]).pvalue)
    for a, b in itertools.combinations(t.columns, 2):
        diff = t[a] - t[b]
        p = wilcoxon(t[a], t[b]).pvalue if (diff != 0).any() else 1.0
        print(f"  {a} vs {b}: {a} better on {(diff < 0).sum()}, worse on {(diff > 0).sum()}, Wilcoxon p = {p:.2e}")
    if prob == "qap" or True:
        print(t.round(2).to_string())
