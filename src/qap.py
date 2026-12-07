"""Quadratic assignment kernels and the Robust Tabu Search (RoTS) of Taillard (1991).

Cost of a permutation p (facility i -> location p[i]):  sum_ij A[i,j] * B[p[i], p[j]].

RoTS, rebuilt from Taillard, E. (1991). Robust taboo search for the quadratic assignment
problem. Parallel Computing 17, 443-455, with the structure of Taillard's public code:
  - neighbourhood: all pairwise exchanges; move values kept in an n x n delta matrix,
    updated in O(1) for pairs disjoint from the last move and in O(n) otherwise
    (O(n^2) per iteration in total);
  - tabu memory tabu[i, l] = last iteration up to which facility i may not return to
    location l; a move (r, s) is forbidden only if BOTH r -> p[s] and s -> p[r] are tabu;
  - tabu tenure drawn uniformly in [0.9 n, 1.1 n] at each move;
  - aspiration: a move is taken regardless of tabu status if it gives a new best solution,
    or if one of its placements has not been used for more than `aspiration` iterations
    (default 5 n^2, the value used in the qap R package's port of Taillard's code);
  - the best non-tabu move is taken (aspired moves have priority).
"""
import time
import numpy as np
from numba import njit


@njit(cache=True)
def qap_cost(A, B, p):
    n = p.shape[0]
    c = 0
    for i in range(n):
        for j in range(n):
            c += A[i, j] * B[p[i], p[j]]
    return c


@njit(cache=True)
def delta_full(A, B, p, r, s):
    pr, ps = p[r], p[s]
    d = (A[r, r] - A[s, s]) * (B[ps, ps] - B[pr, pr]) + (A[r, s] - A[s, r]) * (B[ps, pr] - B[pr, ps])
    for k in range(p.shape[0]):
        if k != r and k != s:
            pk = p[k]
            d += (A[k, r] - A[k, s]) * (B[pk, ps] - B[pk, pr]) + (A[r, k] - A[s, k]) * (B[ps, pk] - B[pr, pk])
    return d


@njit(cache=True)
def delta_fast(A, B, p, old, r, s, u, v):
    """Delta of exchange (u, v) after exchange (r, s) was applied; p is the new permutation."""
    return old + (A[r, u] - A[r, v] + A[s, v] - A[s, u]) * (B[p[s], p[u]] - B[p[s], p[v]] + B[p[r], p[v]] - B[p[r], p[u]]) \
               + (A[u, r] - A[v, r] + A[v, s] - A[u, s]) * (B[p[u], p[s]] - B[p[v], p[s]] + B[p[v], p[r]] - B[p[u], p[r]])


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def rots_core(A, B, p, n_iter, tmin, tmax, aspiration, max_cpu_iters_check, D, tabu, it0, cur, best, cbest):
    """Run n_iter RoTS iterations in place (state: p, D, tabu, cur, best, cbest)."""
    n = p.shape[0]
    for it in range(it0 + 1, it0 + n_iter + 1):
        ri, rj = -1, -1
        rd = np.int64(1) << 62
        already_aspired = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                d = D[i, j]
                ti, tj = tabu[i, p[j]], tabu[j, p[i]]
                allowed = (ti < it) or (tj < it)
                aspired = (ti < it - aspiration) or (tj < it - aspiration) or (cur + d < cbest)
                if (aspired and not already_aspired) or (aspired and already_aspired and d < rd) or \
                   ((not aspired) and (not already_aspired) and allowed and d < rd):
                    ri, rj, rd = i, j, d
                    if aspired:
                        already_aspired = True
        if ri < 0:                         # all moves tabu: random move
            ri = np.random.randint(0, n - 1)
            rj = np.random.randint(ri + 1, n)
            rd = D[ri, rj]
        tabu[ri, p[ri]] = it + tmin + np.random.randint(0, tmax - tmin + 1)
        tabu[rj, p[rj]] = it + tmin + np.random.randint(0, tmax - tmin + 1)
        t = p[ri]; p[ri] = p[rj]; p[rj] = t
        cur += rd
        if cur < cbest:
            cbest = cur
            for k in range(n):
                best[k] = p[k]
        for i in range(n - 1):
            for j in range(i + 1, n):
                if i != ri and i != rj and j != ri and j != rj:
                    D[i, j] = delta_fast(A, B, p, D[i, j], ri, rj, i, j)
                else:
                    D[i, j] = delta_full(A, B, p, i, j)
    return cur, cbest


def rots(A, B, seed, max_iter=None, time_limit_s=None, p0=None, aspiration=None, chunk=None):
    """Robust tabu search. Stops after max_iter iterations or time_limit_s CPU seconds.
    Returns (best_perm, best_cost, iterations)."""
    A = np.ascontiguousarray(A, dtype=np.int64); B = np.ascontiguousarray(B, dtype=np.int64)
    n = A.shape[0]
    _seed(seed)
    rng = np.random.default_rng(seed)
    p = rng.permutation(n).astype(np.int64) if p0 is None else np.asarray(p0, np.int64).copy()
    tmin, tmax = int(np.floor(0.9 * n)), int(np.ceil(1.1 * n))
    asp = 5 * n * n if aspiration is None else int(aspiration)
    D = np.zeros((n, n), np.int64)
    for i in range(n - 1):
        for j in range(i + 1, n):
            D[i, j] = delta_full(A, B, p, i, j)
    tabu = np.zeros((n, n), np.int64)
    cur = qap_cost(A, B, p); best = p.copy(); cbest = cur
    it = 0
    t0 = time.process_time()
    step = chunk or max(1, 2000 // n)
    while True:
        k = step
        if max_iter is not None:
            k = min(k, max_iter - it)
            if k <= 0:
                break
        if time_limit_s is not None and time.process_time() - t0 >= time_limit_s:
            break
        cur, cbest = rots_core(A, B, p, k, tmin, tmax, asp, 0, D, tabu, it, cur, best, cbest)
        it += k
    return best, int(cbest), it
