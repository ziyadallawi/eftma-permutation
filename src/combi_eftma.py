"""EFTMA for permutation problems: decoders, local search hooks and a CPU-time evaluator.

EFTMA itself is used unchanged (ftma2.py, configuration eftma_config: N0 = 10D with linear
population size reduction to 4, scout limit 5D, p = r = 0.7, keys in [0, 1]).

Decoders (continuous vector x in [0, 1]^n -> permutation):
  "rk"     random keys (Bean 1994): jobs/facilities ordered by increasing key.
           Note: the smallest-position-value rule (SPV, Tasgetiren et al. 2007) gives the
           same permutation as random keys, so it is not a separate encoding here.
  "lehmer" Lehmer code: digit_k = floor(x_k * (n - k)) picks the digit_k-th remaining item.
  "neh"    (PFSP only) problem-aware decoder: the random-key order is used as the NEH
           priority list, and each job is inserted at its best position.

Local search after decoding (optional, `ls=True`):
  PFSP: insertion iterative improvement (same routine as IG_RS_LS);
  QAP:  first-improvement 2-swap until a local optimum (`ls=True`), or a short robust
        tabu search of k*n iterations started from the decoded permutation (`ls="rots:k"`),
        as in the memetic use of short Ro-TS runs by Stützle & Hoos (2000), MMAS-QAP_TS.

Lamarckian write-back (optional, `lamarck=True`): after decoding (and local search), the
vector in the population is overwritten by an encoding of the final permutation.
"""
import time
import numpy as np
from numba import njit

from ftma2 import ftma2, eftma_config
from pfsp import makespan, neh_from_order, insertion_ls
from qap import qap_cost, delta_full, rots


# ---------------------------------------------------------------- decoders / encoders
@njit(cache=True)
def lehmer_decode(x):
    n = x.shape[0]
    items = np.arange(n)
    perm = np.empty(n, np.int64)
    L = n
    for k in range(n):
        d = int(x[k] * L)
        if d >= L:
            d = L - 1
        if d < 0:
            d = 0
        perm[k] = items[d]
        for t in range(d, L - 1):
            items[t] = items[t + 1]
        L -= 1
    return perm


@njit(cache=True)
def lehmer_encode(perm):
    n = perm.shape[0]
    items = np.arange(n)
    x = np.empty(n)
    L = n
    for k in range(n):
        d = 0
        while items[d] != perm[k]:
            d += 1
        x[k] = (d + 0.5) / L
        for t in range(d, L - 1):
            items[t] = items[t + 1]
        L -= 1
    return x


def rk_encode(perm, x_old):
    """Keep the multiset of key values; give the k-th smallest key to perm[k]."""
    x = np.empty_like(x_old)
    x[perm] = np.sort(x_old)
    return x


# ---------------------------------------------------------------- QAP local search
@njit(cache=True)
def qap_2swap_ls(A, B, p, c):
    n = p.shape[0]
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                d = delta_full(A, B, p, i, j)
                if d < 0:
                    t = p[i]; p[i] = p[j]; p[j] = t
                    c += d
                    improved = True
    return p, c


# ---------------------------------------------------------------- evaluator
class TimeEvaluator:
    """Batch evaluator for ftma2 with a CPU-time budget. Keeps the best permutation."""

    def __init__(self, cost_of_row, time_limit_s):
        self.cost_of_row, self.T = cost_of_row, time_limit_s
        self.t0 = time.process_time()
        self.nfe, self.max = 0, 1.0          # ftma2's LPSR reads nfe / max
        self.best_cost, self.best_perm = np.inf, None

    @property
    def done(self):
        el = time.process_time() - self.t0
        self.nfe = min(el / self.T, 1.0)      # fraction of the budget used
        return el >= self.T

    def __call__(self, X):
        X = np.atleast_2d(X)
        F = np.empty(X.shape[0])
        for i in range(X.shape[0]):
            c, perm = self.cost_of_row(X[i])   # may overwrite X[i] (Lamarckian)
            F[i] = c
            if c < self.best_cost:
                self.best_cost, self.best_perm = c, perm.copy()
            if self.done:
                F[i + 1:] = np.inf
                break
        return F


# ---------------------------------------------------------------- problem wrappers
def make_cost(problem, data, decoder="rk", ls=False, lamarck=False):
    if problem == "pfsp":
        P = data

        def cost(x):
            if decoder == "lehmer":
                perm = lehmer_decode(x)
                c = makespan(P, perm)
            elif decoder == "neh":
                perm, c = neh_from_order(P, np.argsort(x, kind="mergesort").astype(np.int64))
            else:
                perm = np.argsort(x, kind="mergesort").astype(np.int64)
                c = makespan(P, perm)
            if ls:
                perm, c = insertion_ls(P, perm, c)
            if lamarck:
                x[:] = lehmer_encode(perm) if decoder == "lehmer" else rk_encode(perm, x)
            return float(c), perm
    else:
        A, B = data

        def cost(x):
            perm = lehmer_decode(x) if decoder == "lehmer" else np.argsort(x, kind="mergesort").astype(np.int64)
            if isinstance(ls, str) and ls.startswith("rots:"):      # short robust tabu search
                L = int(float(ls.split(":")[1]) * A.shape[0])
                perm, c, _ = rots(A, B, seed=int(np.random.randint(0, 2**31 - 1)), max_iter=L, p0=perm)
            else:
                c = qap_cost(A, B, perm)
                if ls:
                    perm, c = qap_2swap_ls(A, B, perm, c)
            if lamarck:
                x[:] = lehmer_encode(perm) if decoder == "lehmer" else rk_encode(perm, x)
            return float(c), perm
    return cost


def eftma_perm(problem, data, n, time_limit_s, seed, decoder="rk", ls=False, lamarck=False):
    """Run EFTMA (frozen parameters) on a permutation problem. Returns (best_perm, best_cost)."""
    from pfsp import _seed as s1
    from qap import _seed as s2
    s1(seed); s2(seed)                        # numba RNG used inside local search
    np.random.seed(seed % (2**32 - 1))        # seeds of the short RoTS runs
    rng = np.random.default_rng(seed)
    ev = TimeEvaluator(make_cost(problem, data, decoder, ls, lamarck), time_limit_s)
    ftma2(ev, n, 0.0, 1.0, rng, **eftma_config(n))
    return ev.best_perm, int(ev.best_cost)
