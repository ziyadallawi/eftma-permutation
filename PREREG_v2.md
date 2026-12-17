# Pre-registration addendum v2 (written on 10 December 2026, before the confirmation run)

## Background
The submitted version (PREREG.md, results F1, F1L and F2) showed that EFTMA with N0 = 10n was worse
than FTMA (N = 50) on the PFSP. Two preliminary cloud experiments on the 44-instance design subset
(C07 and C08, 3 runs, t = 30; reports in results) showed that a cost-aware N0 helps only partly,
and that EFTMA with N0 = 50 reduced linearly to 4 (EFTMA-50L) matched FTMA and beat BRKGA on the PFSP
and had the lowest error on 10 QAP instances. The subset overlaps the F1 instances, so this run
is a confirmation on the full sets with 10 runs, not an independent test set.

## New engine
EFTMA-50L: all EFTMA operators and settings (vector step phi ~ U(0, 2), difference exploration,
p-best guide 10 %, binomial crossover CR = 0.5, p = r = 0.7, scouts after 5n failed generations),
initial population N0 = 50 reduced linearly with the consumed CPU time to 4.
N0 = 50 is the population of FTMA; it was not tuned.

## Runs (final/run_v2.py)
Same instances, budgets, seed formula, local search and Lamarckian setting as F1 (t = 30, 60; 10 runs),
F1L (reduced: 48 instances, t = 30, 3 runs) and F2 (40 QAP instances, t = 30, 60, 120; 10 runs, RoTS(4n)).
Same computer as the earlier runs.

## Hypotheses and analysis (final/analyse_v2.py)
Per-instance mean RPD over the runs; two-sided Wilcoxon signed-rank tests, Holm correction within each
table (experiment x t).
- H6 (main): on F1, EFTMA-50L differs from FTMA (expected direction: not worse).
- H7: on F1, EFTMA-50L is better than BRKGA and better than EFTMA (N0 = 10n).
- H8: on F2, EFTMA-50L+RoTS(4) is better than EFTMA+RoTS(4) and than BRKGA+RoTS(4).
- Reported without a hypothesis: comparisons with IG and RoTS, MS-RoTS(20), the F1L table, and the
  RoTS gap test of H3 repeated for EFTMA-50L.
All results will be reported whatever their direction.
