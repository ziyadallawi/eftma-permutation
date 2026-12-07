import os, glob, pandas as pd
here = os.path.dirname(__file__)
d = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(here, "..", "results", "c01_ig_t60_w*.csv"))])
ub = pd.read_csv(os.path.join(here, "..", "data", "bks", "Taillard_UB_v13.csv")).set_index("Name").UB
d["rpd"] = 100 * (d.cmax - d.inst.map(ub)) / d.inst.map(ub)
d["grp"] = d.n.astype(str) + "x" + d.m.astype(str)
order = ["20x5","20x10","20x20","50x5","50x10","50x20","100x5","100x10","100x20","200x10","200x20","500x20"]
g = d.groupby("grp").agg(results=("rpd", "size"), runs=("run", "nunique"), arpd=("rpd", "mean")).reindex(order)
print(g.round(3).to_string())
full = d.groupby("inst").run.nunique()
print("instances with >=1 run:", full.size, "| overall ARPD (all results) %.3f" % d.rpd.mean(),
      "| ARPD over groups %.3f" % g.arpd.mean())
