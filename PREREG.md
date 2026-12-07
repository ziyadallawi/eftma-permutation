# Pre-registration: final experiments of the EFTMA-3 combinatorial study

Fixed on 2026-12-05, before any final run. Changes after this date are listed at the end with
their reason; results are reported whatever they show.

## Framing (author's decision, 2026-12-04)
A methodological study of how a continuous metaheuristic (EFTMA-3, frozen parameters) behaves
on permutation problems through a random-key decoding layer, and how it compares with the
specialised state of the art at equal CPU time. No superiority claim is made in advance.

## Preliminary evidence that motivated the hypotheses (subset runs, not reused as final data)
- C03-C04 (PFSP, 44 instances): IG_RS_LS 0.355 % ARPD vs best EFTMA-3 configuration
  (random keys + insertion LS + Lamarckian write-back) 0.856 %.
- C05 (QAP, 10 medium instances): EFTMA-3 + short Ro-TS + Lamarckian = Ro-TS (0.112 vs 0.113 %).
- C06 (QAP, 10 instances with n >= 60, t = 30): Ro-TS 0.308 % vs EFTMA-3 + Ro-TS(4n) 0.393 %.

## Experiment F1: PFSP, engines in a shared framework
- Instances: Taillard (120) and VRF-small (240). VRF-large (240) only in F1L.
- Budget: n*(m/2)*t ms CPU, t in {30, 60} (F1L: t = 30 only).
- Algorithms: IG_RS_LS (Ruiz & Stützle 2007), and six continuous engines with the same random-key
  decoding, insertion local search and Lamarckian write-back: EFTMA-3, BRKGA, L-SHADE, DE, PSO, FTMA.
  F1L: EFTMA-3, BRKGA, L-SHADE, IG.
- 10 independent runs per (instance, algorithm, t).
- H1 (two-sided): within the shared framework, EFTMA-3's mean rank differs from those of the
  other five engines. Reported as the full ranking, not as a win.
- H2 (one-sided, expected): IG has lower ARPD than every continuous engine.

## Experiment F2: QAP, budget scaling
- Instances (40): tai20a-tai100a (9), nug30, sko42-sko100a (8), wil100, bur26a-h (8), kra30a/b,
  ste36a/b, tai20b-tai100b (9).
- Budget: n*(n/2)*t ms CPU, t in {30, 60, 120}.
- Configurations: Ro-TS (one run for the whole budget); MS-Ro-TS(20n) (restarts from random
  permutations); EFTMA-3 + Ro-TS(4n); EFTMA-3 + Ro-TS(20n); BRKGA + Ro-TS(4n); L-SHADE + Ro-TS(4n);
  all memetic variants with Lamarckian write-back.
- 10 independent runs.
- **Primary hypothesis H3:** the gap d(t) = ARPD(EFTMA-3 + Ro-TS(4n)) - ARPD(Ro-TS) shrinks
  as the budget grows. Test: one-sided Wilcoxon signed-rank test of d(120) < d(30) over the 40
  instances (per-instance means over 10 runs), alpha = 0.05. EFTMA-3 + Ro-TS(4n) is the primary
  variant because it was the better EFTMA-3 variant in C06.
- H4: at each t, EFTMA-3 + Ro-TS(4n) vs MS-Ro-TS(20n) (does the engine add value beyond restarts?).
- H5: at each t, EFTMA-3 + Ro-TS(4n) vs BRKGA + Ro-TS(4n) and L-SHADE + Ro-TS(4n).

## Analysis (fixed; implemented in final/analyse_final.py before the runs)
- Response: RPD = 100 (C - BKS) / BKS. BKS: Taillard/VRF from Brunner v13; QAPLIB from the
  solution files, after checking them against the current list at qaplib.mgi.polymtl.ca.
- Per instance: mean RPD over the 10 runs. Across instances: ARPD, mean Friedman rank,
  Friedman test, and pairwise two-sided Wilcoxon signed-rank tests with Holm correction
  (alpha = 0.05). For each pair: wins/ties/losses by instance.
- Results reported by group (instance size class) and overall, for every t.
- CPU overshoot (cpu_s - budget_s) is reported; runs are not discarded.

## Fixed implementation details
- CPU time via time.process_time; numba kernels compiled in each worker before timing.
- Seeds: deterministic function of (run, t, instance, algorithm), see run_final.py.
- No parameter of any algorithm is tuned on these instances.

## Deviations log
- **2026-12-07, F1L reduced to an exploratory run.** Reason: compute time only. On the author's
  machine (Intel Core i7-13620H laptop, 6 performance + 4 efficiency cores, 16 threads, 32 GB,
  Windows) the runs took about 3.5-4 times longer than estimated, so the full F1L (720 CPU h)
  would have needed about 7 days. Decided before any F1 or F1L result was opened (F1.csv was
  checked for completeness only: rows, runs per cell, overshoot). F2 results (QAP) had been
  seen; they concern a different problem and do not bear on this choice.
  New F1L: VRF-large instances k = 1, 2 of each of the 24 (n, m) groups (48 instances),
  3 runs, t = 30, the same four algorithms. F1L results are reported descriptively only
  (ARPD by size group, wins/ties/losses), as supporting evidence; no hypothesis rests on them.
- **2026-12-07, QAPLIB best-known values checked** against qaplib.mgi.polymtl.ca (page
  updated 27 May 2018), as planned. One value differed: tai100a, now 21044752 (was 21052466 in
  the bundled solution file). The current value is used. No run in F2 beat any listed value.
- **Machine note for F1 and F2:** same laptop as above, 16 parallel workers. The hybrid CPU adds
  run-to-run variance in the work done per CPU second; task order interleaves all algorithms,
  so this does not favour any algorithm.
