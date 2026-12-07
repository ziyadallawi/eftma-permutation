"""Pre-registered analysis of the final experiments (see PREREG.md). Fixed before the runs.

Usage: python final/analyse_final.py [results_dir]   -> writes tables to <results_dir>/analysis/
"""
import itertools, os, sys
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results")
OUT = os.path.join(RES, "analysis"); os.makedirs(OUT, exist_ok=True)
D = os.path.join(ROOT, "data")


def bks():
    s = [pd.read_csv(os.path.join(D, "bks", f)).set_index("Name").UB
         for f in ("Taillard_UB_v13.csv", "VFRsmall_UB_v13.csv", "VFRlarge_UB_v13.csv")]
    q = pd.read_csv(os.path.join(D, "qaplib_check.csv")).set_index("name")
    s.append(q.sln_cost.fillna(q.computed))
    return pd.concat(s)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run
    return adj


def compare(t, label, f):
    """t: instances x algorithms table of mean RPD."""
    f.write(f"\n### {label}: {len(t)} instances\n\n")
    s = pd.DataFrame({"ARPD %": t.mean(), "mean rank": t.rank(axis=1).mean()}).sort_values("mean rank")
    f.write(s.round(3).to_markdown() + "\n")
    if t.shape[1] > 2:
        f.write(f"\nFriedman p = {friedmanchisquare(*[t[c] for c in t]).pvalue:.2e}\n")
    rows = []
    for a, b in itertools.combinations(s.index, 2):
        x = t[a] - t[b]
        p = wilcoxon(t[a], t[b]).pvalue if (x != 0).any() else 1.0
        rows.append((a, b, int((x < 0).sum()), int((x == 0).sum()), int((x > 0).sum()), p))
    w = pd.DataFrame(rows, columns=["A", "B", "A better", "tie", "A worse", "p"])
    w["p (Holm)"] = holm(w.p)
    f.write("\n" + w.to_markdown(index=False, floatfmt=".3g") + "\n")


def main():
    B = bks()
    with open(os.path.join(OUT, "report.md"), "w") as f:
        for exp in ("F1", "F1L", "F2"):
            p = os.path.join(RES, f"{exp}.csv")
            if not os.path.exists(p):
                continue
            d = pd.read_csv(p)
            d["rpd"] = 100 * (d.cost - d.inst.map(B)) / d.inst.map(B)
            d["over_s"] = d.cpu_s - d.budget_s
            f.write(f"\n## {exp}\n\nruns per cell: min {d.groupby(['inst','algo','t']).run.nunique().min()}, "
                    f"max CPU overshoot {d.over_s.max():.2f} s (median {d.over_s.median():.3f} s)\n")
            for t, g in d.groupby("t"):
                tab = g.groupby(["inst", "algo"]).rpd.mean().unstack().dropna()
                tab.to_csv(os.path.join(OUT, f"{exp}_t{t}_mean_rpd.csv"))
                compare(tab, f"{exp}, t = {t}, all instances", f)
                if exp.startswith("F1"):
                    g = g.assign(grp=g.n.astype(str) + "x" + g.m.astype(str))
                    by = g.groupby(["grp", "algo"]).rpd.mean().unstack()
                    f.write(f"\nARPD % by size group (t = {t}):\n\n" + by.round(3).to_markdown() + "\n")
            if exp == "F2":                      # primary hypothesis H3
                m = d.groupby(["inst", "algo", "t"]).rpd.mean().unstack(["algo", "t"])
                gap = {t: m[("EFTMA+RoTS(4)", t)] - m[("RoTS", t)] for t in sorted(d.t.unique())}
                f.write("\n### H3: gap d(t) = ARPD(EFTMA+RoTS(4)) - ARPD(RoTS)\n\n")
                for t, x in gap.items():
                    f.write(f"- t = {t}: mean gap {x.mean():.3f} %\n")
                if 30 in gap and 120 in gap:
                    x = gap[120] - gap[30]
                    p = wilcoxon(gap[120], gap[30], alternative="less").pvalue if (x != 0).any() else 1.0
                    f.write(f"\nOne-sided Wilcoxon d(120) < d(30): {int((x < 0).sum())} instances shrink, "
                            f"{int((x > 0).sum())} grow, p = {p:.3g}\n")
    print(open(os.path.join(OUT, "report.md")).read())


if __name__ == "__main__":
    main()
