"""Figure: ARPD of the six F2 configurations on the 40 QAP instances against t.
Usage: python figures/plot_f2.py   -> figures/f2_budget.pdf and .png
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
d = pd.read_csv(os.path.join(ROOT, "results", "F2.csv"))
q = pd.read_csv(os.path.join(ROOT, "data", "qaplib_check.csv")).set_index("name")
bks = q.sln_cost.fillna(q.computed)
d["rpd"] = 100 * (d.cost - d.inst.map(bks)) / d.inst.map(bks)
arpd = d.groupby(["t", "inst", "algo"]).rpd.mean().groupby(["t", "algo"]).mean().unstack()
print(arpd.round(3).T.to_string())

style = {"RoTS": ("k", "o", "-"), "MS-RoTS(20)": ("0.5", "s", "--"), "EFTMA+RoTS(4)": ("C0", "^", "-"),
         "EFTMA+RoTS(20)": ("C9", "v", "-."), "BRKGA+RoTS(4)": ("C1", "D", ":"), "L-SHADE+RoTS(4)": ("C6", "x", "--")}
fig, ax = plt.subplots(figsize=(3.5, 3.2))
for a, (c, m, ls) in style.items():
    ax.plot(arpd.index, arpd[a], color=c, marker=m, linestyle=ls, ms=4, lw=1.2, label=a.replace("(4)", "(4n)").replace("(20)", "(20n)"))
ax.set_xscale("log", base=2); ax.set_xticks(arpd.index); ax.set_xticklabels(arpd.index)
ax.set_xlabel("Time parameter $t$"); ax.set_ylabel("ARPD (%)"); ax.grid(alpha=0.3)
ax.legend(fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(ROOT, "figures", f"f2_budget.{ext}"), dpi=300, bbox_inches="tight")
