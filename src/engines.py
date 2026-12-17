"""Continuous search engines on permutation problems through one shared decoding layer.

Every engine sees the same objective: keys in [0, 1]^n -> random-key decoding -> optional
local search -> optional Lamarckian write-back (combi_eftma.make_cost). Only the search
engine differs, so differences between engines are attributable to the engine itself.

Engines (parameters are the published defaults; none were tuned on these instances):
  EFTMA  ftma2 with the frozen configuration (N0 = 10n, LPSR to 4, scout limit 5n, p = r = 0.7)
  FTMA     Allawi et al. (2019), N = 50
  DE       DE/rand/1/bin, F = 0.5, CR = 0.9, N = 50
  PSO      inertia weight 0.7298, c1 = c2 = 1.49618, N = 50
  L-SHADE  Tanabe & Fukunaga (2014), N0 = 18n, H = 6
  BRKGA    Goncalves & Resende (2011): population p = max(50, n), elite 20 %, mutants 15 %,
           elite-parent inheritance probability 0.7 (within the ranges they recommend:
           elite 10-25 %, mutants 10-30 %, rho_e 0.5-0.8)
"""
import numpy as np

from algos_batch import ftma, de, pso, lshade
from ftma2 import ftma2, eftma_config, eftma_ls_config
from combi_eftma import TimeEvaluator, make_cost
from pfsp import _seed as _seed_pfsp
from qap import _seed as _seed_qap


def brkga(ev, D, lb, ub, rng, p=None, pe=0.20, pm=0.15, rho=0.7):
    p = p or max(50, D)
    ne, nm = max(1, int(round(pe * p))), max(1, int(round(pm * p)))
    X = rng.random((p, D))
    F = ev(X)
    while not ev.done:
        o = np.argsort(F)
        X, F = X[o], F[o]
        nc = p - ne - nm
        mut = rng.random((nm, D))
        ea = X[rng.integers(0, ne, nc)]
        na = X[ne + rng.integers(0, p - ne, nc)]
        child = np.where(rng.random((nc, D)) < rho, ea, na)
        new = np.vstack([child, mut])
        Fn = ev(new)
        X = np.vstack([X[:ne], new])
        F = np.concatenate([F[:ne], Fn])
    return None


def _eftma(ev, D, lb, ub, rng):
    return ftma2(ev, D, lb, ub, rng, **eftma_config(D))


def _eftma_50l(ev, D, lb, ub, rng):
    """EFTMA with N0 = 50 reduced to 4 (the setting used in the paper on the combinatorial problems)."""
    return ftma2(ev, D, lb, ub, rng, **eftma_ls_config(D))


# "EFTMA" is the setting fixed on CEC2017 (N0 = 10n), called "EFTMA (N0 = 10n)" in the paper;
# "EFTMA-50L" is the setting called "EFTMA" in the paper (see README, Naming).
ENGINES = {"EFTMA": _eftma, "EFTMA-50L": _eftma_50l, "FTMA": ftma, "DE": de, "PSO": pso, "L-SHADE": lshade, "BRKGA": brkga}


def solve(engine, problem, data, n, time_limit_s, seed, ls=True, lamarck=True):
    """Run one engine on one instance. Returns (best_perm, best_cost)."""
    _seed_pfsp(seed); _seed_qap(seed)
    np.random.seed(seed % (2**32 - 1))
    rng = np.random.default_rng(seed)
    ev = TimeEvaluator(make_cost(problem, data, "rk", ls, lamarck), time_limit_s)
    ENGINES[engine](ev, n, 0.0, 1.0, rng)
    return ev.best_perm, int(ev.best_cost)
