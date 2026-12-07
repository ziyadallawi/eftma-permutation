"""Average Friedman ranks (mean error per function) and Wilcoxon wins/ties/losses of EFTMA.
Usage: python cec2017/analyse_cec.py D
"""
import os, sys
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = int(sys.argv[1])
d = pd.read_csv(os.path.join(ROOT, "results", f"cec2017_runs_D{D}.csv"))
d["error"] = np.where(d.error < 1e-8, 0.0, d.error)
ALG = ["EFTMA", "FTMA", "PSO", "DE", "L-SHADE"]
mean = d.groupby(["fid", "alg"]).error.mean().unstack("alg")[ALG]
print(f"D = {D}, runs = {d.groupby(['fid', 'alg']).size().min()}")
print(mean.rank(axis=1).mean().sort_values().round(2).to_string())
print(f"Friedman p = {friedmanchisquare(*[mean[a].values for a in ALG]).pvalue:.1e}")
for x in ALG[1:]:
    w = t = l = 0
    for f in range(1, 30):
        u = d[(d.fid == f) & (d.alg == "EFTMA")].sort_values("run").error.values
        v = d[(d.fid == f) & (d.alg == x)].sort_values("run").error.values
        if np.allclose(u, v) or wilcoxon(u, v).pvalue >= 0.05:
            t += 1
        elif np.median(u) < np.median(v) or (np.median(u) == np.median(v) and u.mean() < v.mean()):
            w += 1
        else:
            l += 1
    print(f"  EFTMA vs {x:8s} {w:2d}/{t:2d}/{l:2d}")
