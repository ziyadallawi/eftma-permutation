# C08 plan: EFTMA against FTMA at the same population size (written before running)

Question: are the EFTMA operators (overshooting vector step, difference exploration, p-best guide,
binomial crossover, scouts) better than the FTMA operators when both use N = 50, the population of FTMA?

Configs: EFTMA-50 (all EFTMA operators, fixed N = 50, no population reduction) and EFTMA-50L
(N0 = 50 reduced linearly to 4). FTMA (N = 50) results are taken from C07 on the PFSP (same seeds, same
machine, same subset); on the QAP FTMA is run here. Subset, seeds, t = 30, 3 runs and the
rk + LS + Lamarckian setting are as in C07 (QAP with RoTS(4n)).

Main comparison (decided now): EFTMA-50 vs FTMA, Wilcoxon signed-rank on the per-instance mean RPD,
two-sided, 0.05, separately for the PFSP (44 instances) and the QAP (10 instances).
EFTMA-50L is secondary.
