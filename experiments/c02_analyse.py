import sys, os, pandas as pd, numpy as np
here = os.path.dirname(__file__); sys.path.insert(0, here)
from c02_rots_validation import REF
d = pd.read_csv(os.path.join(here, "..", "results", "c02_rots.csv"))
bks = pd.read_csv(os.path.join(here, "..", "data", "qaplib_check.csv")).set_index("name").sln_cost
d["dev"] = 100 * (d.cost - d.inst.map(bks)) / d.inst.map(bks)
g = d.groupby("group", sort=False).agg(runs=("run", "nunique"), ours=("dev", "mean")).reset_index()
g["published"] = g.group.map(REF); g["diff"] = g.ours - g.published
print(g.round(3).to_string(index=False))
print("mean ours %.3f  published %.3f  | Spearman rho %.2f" % (g.ours.mean(), g.published.mean(), g.ours.corr(g.published, method="spearman")))
