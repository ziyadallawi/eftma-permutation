"""Figure 1 of the paper: ARPD of the seven F2 configurations on the 40 QAP instances against t.
Usage: python figures/plot_f2.py   -> figures/f2_budget.pdf and .png
Labels: "EFTMA-50L" in the files is "EFTMA" in the paper, "EFTMA" in the files is "EFTMA (N0 = 10n)".
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
d = pd.concat([pd.read_csv(os.path.join(ROOT, "results", f)) for f in ("F2.csv", "F2v2.csv")])
q = pd.read_csv(os.path.join(ROOT, "data", "qaplib_check.csv")).set_index("name")
bks = q.sln_cost.fillna(q.computed)
d["rpd"] = 100 * (d.cost - d.inst.map(bks)) / d.inst.map(bks)
arpd = d.groupby(["t", "inst", "algo"]).rpd.mean().groupby(["t", "algo"]).mean().unstack()
print(arpd.round(3).T.to_string())

style = {  # file label: (paper label, colour, marker, line style)
    "RoTS": ("RoTS", "k", "o", "-"),
    "EFTMA-50L+RoTS(4)": ("EFTMA+RoTS(4n)", "C3", "*", "-"),
    "EFTMA+RoTS(4)": ("EFTMA ($N_0$=10n)+RoTS(4n)", "C0", "^", "-"),
    "EFTMA+RoTS(20)": ("EFTMA ($N_0$=10n)+RoTS(20n)", "C9", "v", "-."),
    "BRKGA+RoTS(4)": ("BRKGA+RoTS(4n)", "C1", "D", ":"),
    "L-SHADE+RoTS(4)": ("L-SHADE+RoTS(4n)", "C6", "x", "--"),
    "MS-RoTS(20)": ("MS-RoTS(20n)", "0.5", "s", "--")}
plt.rcParams.update({"font.size": 8})
fig, ax = plt.subplots(figsize=(3.45, 3.3))
for k, (lab, c, m, ls) in style.items():
    ax.plot(arpd.index, arpd[k], color=c, marker=m, linestyle=ls, ms=4.5 if m == "*" else 3.5,
            lw=1.6 if k.startswith("EFTMA-50L") else 1.0, label=lab)
ax.set_xscale("log", base=2); ax.set_xticks(arpd.index); ax.set_xticklabels(arpd.index)
ax.set_xlabel("Time parameter $t$"); ax.set_ylabel("ARPD (%)"); ax.grid(alpha=0.3)
ax.legend(fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(ROOT, "figures", f"f2_budget.{ext}"), dpi=200, bbox_inches="tight")
