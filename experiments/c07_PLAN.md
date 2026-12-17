# C07 plan: cost-aware initial population (written before running)

Question: does sizing EFTMA's initial population by the measured evaluation cost improve it
on the PFSP, where each evaluation contains an insertion local search?

Variant EFTMA-A(f): probe 5 random solutions, measure the budget share per evaluation, and set
N0 = clip(round(f / share), 10, 10n). All other settings as in EFTMA. On CEC2017 the variant
is identical to EFTMA (checked on two functions).

Design: the C03/C04 representative subset (44 PFSP instances, t = 30), 3 runs, seeds as C04,
rk + insertion LS + Lamarckian for every engine. Configs: EFTMA, EFTMA-A(0.02), EFTMA-A(0.05),
EFTMA-A(0.10), FTMA, BRKGA. QAP part (10 instances, t = 30, RoTS(4n) + Lamarckian, 3 runs):
EFTMA, EFTMA-A(0.05), BRKGA.

Main comparison (decided now): EFTMA-A(0.05) against EFTMA, FTMA and BRKGA, Wilcoxon signed-rank on
the per-instance mean RPD (two-sided, 0.05), reported with W/T/L counts and ARPD.
The other two values of f are a sensitivity check only. f is not chosen after seeing results:
if 0.05 is not the best of the three, this is reported, and f = 0.05 stays the main variant.
