"""Permutation flow shop (makespan) kernels, NEH and the Iterated Greedy of Ruiz & Stützle (2007).

Conventions: P is an (m, n) int64 array, P[i, j] = time of job j on machine i.
A sequence is an int64 array of job indices (0-based).

Rebuilt from the published description:
  Ruiz, R., Stützle, T. (2007). A simple and effective iterated greedy algorithm for the
  permutation flowshop scheduling problem. EJOR 177(3), 2033-2049.
  - NEH initial solution (jobs by non-increasing total processing time), with the
    insertion speed-up of Taillard (1990).
  - Destruction: remove d random jobs (d = 4); construction: NEH-reinsert them in the
    order they were removed, each at its best position.
  - IG_RS_LS: iterative-improvement insertion local search (jobs taken in random order,
    each removed and reinserted at its best position; repeat until a full pass brings no
    improvement), applied to the initial solution and after every construction.
  - Acceptance: constant-temperature simulated-annealing-like rule,
    Temperature = T * sum(P) / (n * m * 10), T = 0.4.
  - Stop: CPU time n * (m / 2) * t ms.
"""
import time
import numpy as np
from numba import njit


@njit(cache=True)
def makespan(P, seq):
    m = P.shape[0]
    C = np.zeros(m, np.int64)
    for k in range(seq.shape[0]):
        j = seq[k]
        C[0] += P[0, j]
        for i in range(1, m):
            C[i] = max(C[i], C[i - 1]) + P[i, j]
    return C[m - 1]


@njit(cache=True)
def best_insertion(P, seq, L, job):
    """Taillard (1990) acceleration: best position to insert `job` into the partial
    sequence seq[:L]. Returns (position, makespan). Ties -> first (leftmost) position."""
    m = P.shape[0]
    e = np.zeros((L + 1, m), np.int64)   # earliest completion (heads)
    q = np.zeros((L + 2, m), np.int64)   # tails
    for k in range(L):
        j = seq[k]
        for i in range(m):
            a = e[k, i] if k > 0 else 0
            b = e[k + 1, i - 1] if i > 0 else 0
            e[k + 1, i] = max(a, b) + P[i, j]
    # shift: e[k] holds the heads after the first k jobs (e[0] = 0)
    for k in range(L - 1, -1, -1):
        j = seq[k]
        for i in range(m - 1, -1, -1):
            a = q[k + 2, i] if k + 1 < L else 0
            b = q[k + 1, i + 1] if i < m - 1 else 0
            q[k + 1, i] = max(a, b) + P[i, j]
    best_pos, best_c = 0, np.int64(1) << 62
    f = np.zeros(m, np.int64)
    for pos in range(L + 1):
        for i in range(m):
            a = e[pos, i]
            b = f[i - 1] if i > 0 else 0
            f[i] = max(a, b) + P[i, job]
        c = 0
        for i in range(m):
            t = f[i] + (q[pos + 1, i] if pos < L else 0)
            if t > c:
                c = t
        if c < best_c:
            best_c, best_pos = c, pos
    return best_pos, best_c


@njit(cache=True)
def insert_at(seq, L, pos, job):
    for k in range(L, pos, -1):
        seq[k] = seq[k - 1]
    seq[pos] = job


@njit(cache=True)
def remove_at(seq, L, pos):
    job = seq[pos]
    for k in range(pos, L - 1):
        seq[k] = seq[k + 1]
    return job


@njit(cache=True)
def neh_from_order(P, order):
    """NEH construction for a given job priority order."""
    n = order.shape[0]
    seq = np.empty(n, np.int64)
    seq[0] = order[0]
    c = 0
    for k in range(1, n):
        pos, c = best_insertion(P, seq, k, order[k])
        insert_at(seq, k, pos, order[k])
    if n == 1:
        c = makespan(P, seq)
    return seq, c


@njit(cache=True)
def neh(P):
    tot = P.sum(axis=0)
    order = np.argsort(-tot, kind="mergesort")   # stable: ties keep index order
    return neh_from_order(P, order)


@njit(cache=True)
def insertion_ls(P, seq, c):
    """Iterative improvement with the insertion neighbourhood (Ruiz & Stützle 2007)."""
    n = seq.shape[0]
    improve = True
    while improve:
        improve = False
        order = np.random.permutation(n)
        for t in range(n):
            job = order[t]
            p = 0
            while seq[p] != job:
                p += 1
            remove_at(seq, n, p)
            pos, cn = best_insertion(P, seq, n - 1, job)
            if cn < c:
                insert_at(seq, n - 1, pos, job)
                c = cn
                improve = True
            else:
                insert_at(seq, n - 1, p, job)
    return seq, c


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def ig_iterations(P, cur, ccur, best, cbest, d, temp, use_ls, n_iter):
    """Run n_iter IG iterations in place; returns (ccur, cbest)."""
    n = cur.shape[0]
    work = np.empty(n, np.int64)
    removed = np.empty(d, np.int64)
    for _ in range(n_iter):
        for k in range(n):
            work[k] = cur[k]
        L = n
        for r in range(d):                      # destruction
            pos = np.random.randint(0, L)
            removed[r] = remove_at(work, L, pos)
            L -= 1
        cnew = 0
        for r in range(d):                      # construction
            pos, cnew = best_insertion(P, work, L, removed[r])
            insert_at(work, L, pos, removed[r])
            L += 1
        if use_ls:
            work, cnew = insertion_ls(P, work, cnew)
        if cnew < ccur:
            for k in range(n):
                cur[k] = work[k]
            ccur = cnew
            if cnew < cbest:
                for k in range(n):
                    best[k] = work[k]
                cbest = cnew
        elif np.random.random() <= np.exp(-(cnew - ccur) / temp):
            for k in range(n):
                cur[k] = work[k]
            ccur = cnew
    return ccur, cbest


def iterated_greedy(P, time_limit_s, seed, d=4, T=0.4, use_ls=True, chunk=None):
    """IG_RS_LS (use_ls=True) or IG_RS (use_ls=False). Returns (best_seq, best_cmax, iterations)."""
    m, n = P.shape
    _seed(seed)
    t0 = time.process_time()
    temp = T * P.sum() / (n * m * 10.0)
    cur, ccur = neh(P)
    if use_ls:
        cur, ccur = insertion_ls(P, cur, ccur)
    best, cbest = cur.copy(), ccur
    it = 0
    step = chunk or 1
    while time.process_time() - t0 < time_limit_s:
        ccur, cbest = ig_iterations(P, cur, ccur, best, cbest, d, temp, use_ls, step)
        it += step
    return best, int(cbest), it
