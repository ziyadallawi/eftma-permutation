"""Analysis of the confirmation run (PREREG_v2.md). Fixed before the run.

Usage: python final/analyse_v2.py [results_dir]   -> <results_dir>/analysis_v2/report_v2.md
Needs results/F1.csv, F1L.csv, F2.csv (finished runs) and F1v2.csv, F1Lv2.csv, F2v2.csv.
"""
import os, sys
import pandas as pd
from scipy.stats import wilcoxon
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE]
import analyse_final as AF                                   # bks(), holm(), compare()

RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(AF.ROOT, "results")
OUT = os.path.join(RES, "analysis_v2"); os.makedirs(OUT, exist_ok=True)
NEW = "EFTMA-50L"
# planned paired tests: (experiment, new algorithm, comparator); Holm over each experiment's list
PLAN = {"F1": [(NEW, "FTMA"), (NEW, "BRKGA"), (NEW, "EFTMA"), (NEW, "IG")],
        "F1L": [(NEW, "BRKGA"), (NEW, "EFTMA"), (NEW, "IG")],
        "F2": [(NEW + "+RoTS(4)", "EFTMA+RoTS(4)"), (NEW + "+RoTS(4)", "BRKGA+RoTS(4)"),
               (NEW + "+RoTS(4)", "MS-RoTS(20)"), (NEW + "+RoTS(4)", "RoTS")]}


def main():
    B = AF.bks()
    f = open(os.path.join(OUT, "report_v2.md"), "w")
    for exp in ("F1", "F1L", "F2"):
        old, new = os.path.join(RES, f"{exp}.csv"), os.path.join(RES, f"{exp}v2.csv")
        if not (os.path.exists(old) and os.path.exists(new)):
            continue
        d = pd.concat([pd.read_csv(old), pd.read_csv(new).assign(exp=exp)])
        d["rpd"] = 100 * (d.cost - d.inst.map(B)) / d.inst.map(B)
        f.write(f"\n## {exp} with {NEW}\n\nmax CPU overshoot of {NEW}: "
                f"{(d[d.algo.str.startswith(NEW)].cpu_s - d[d.algo.str.startswith(NEW)].budget_s).max():.2f} s\n")
        for t, g in d.groupby("t"):
            tab = g.groupby(["inst", "algo"]).rpd.mean().unstack().dropna()
            f.write(f"\n### {exp}, t = {t}: {len(tab)} instances\n\n")
            s = pd.DataFrame({"ARPD %": tab.mean(), "mean rank": tab.rank(axis=1).mean()}).sort_values("mean rank")
            f.write(s.round(3).to_markdown() + "\n\nPlanned tests (two-sided Wilcoxon, Holm within this table):\n\n")
            rows = []
            for a, b in PLAN[exp]:
                if a in tab and b in tab:
                    x = tab[a] - tab[b]
                    p = wilcoxon(tab[a], tab[b]).pvalue if (x != 0).any() else 1.0
                    rows.append((a, b, int((x < 0).sum()), int((x == 0).sum()), int((x > 0).sum()), p))
            w = pd.DataFrame(rows, columns=["A", "B", "A better", "tie", "A worse", "p"])
            w["p (Holm)"] = AF.holm(w.p)
            f.write(w.to_markdown(index=False, floatfmt=".3g") + "\n")
            tab.to_csv(os.path.join(OUT, f"{exp}_t{t}_mean_rpd.csv"))
        if exp == "F2":                                       # H3 repeated for the new variant
            m = d.groupby(["inst", "algo", "t"]).rpd.mean().unstack(["algo", "t"])
            gap = {t: m[(NEW + "+RoTS(4)", t)] - m[("RoTS", t)] for t in (30, 60, 120)}
            f.write(f"\n### Gap to RoTS of {NEW}+RoTS(4)\n\n")
            for t, x in gap.items():
                f.write(f"- t = {t}: mean gap {x.mean():.3f} %\n")
            x = gap[120] - gap[30]
            p = wilcoxon(gap[120], gap[30], alternative="less").pvalue if (x != 0).any() else 1.0
            f.write(f"\nOne-sided Wilcoxon gap(120) < gap(30): {int((x < 0).sum())} shrink, {int((x > 0).sum())} grow, p = {p:.3g}\n")
    f.close()
    print(open(os.path.join(OUT, "report_v2.md")).read())


if __name__ == "__main__":
    main()
