"""Population-based optimizers with batch (vectorised) objective evaluation.

Common interface:  alg(ev, D, lb, ub, rng, **params)
  ev  : Evaluator (counts evaluations, enforces the budget, records the
        best-so-far error at checkpoints)
All algorithms run until ev.done. Bounds are scalars (CEC: [-100, 100]).

FTMA      : Allawi et al., Processes 2019 (generation-synchronous version)
EFTMA     : the enhanced FTMA of this study (ftma2.py, eftma_config)
PSO       : inertia-weight PSO with constriction values (w=0.7298, c=1.49618)
DE        : DE/rand/1/bin (F=0.5, CR=0.9)
L-SHADE   : Tanabe & Fukunaga (2014)
"""
import numpy as np


class Evaluator:
    def __init__(self, f, max_nfe, checkpoints):
        self.f, self.max = f, max_nfe
        self.nfe = 0
        self.best = np.inf
        self.cp = sorted(int(c * max_nfe) for c in checkpoints)
        self.curve = []
        self._ci = 0

    @property
    def done(self):
        return self.nfe >= self.max

    def __call__(self, X):
        X = np.atleast_2d(X)
        m = X.shape[0]
        rem = self.max - self.nfe
        out = np.full(m, np.inf)
        k = min(m, max(rem, 0))
        if k > 0:
            y = self.f(X[:k])
            y = np.where(np.isnan(y), np.inf, y)
            out[:k] = y
            # best-so-far at each evaluation, for exact checkpoint recording
            run = np.minimum.accumulate(np.concatenate([[self.best], y]))[1:]
            while self._ci < len(self.cp) and self.cp[self._ci] <= self.nfe + k:
                self.curve.append(run[self.cp[self._ci] - self.nfe - 1])
                self._ci += 1
            self.best = run[-1]
            self.nfe += k
        return out


def _rand_other(rng, N):
    j = rng.integers(0, N - 1, N)
    return j + (j >= np.arange(N))


# ------------------------------------------------------------------ FTMA family
def ftma(ev, D, lb, ub, rng, N=50, p=0.7, r=0.7, a=0.0, b=1.0, cr=1.0, limit=0):
    X = lb + rng.random((N, D)) * (ub - lb)
    F = ev(X)
    g = np.argmin(F); xg, fg = X[g].copy(), F[g]
    trials = np.zeros(N, int)

    def move(Xs, G):
        n = Xs.shape[0]
        phi = a + (b - a) * rng.random((n, D))
        Y = Xs + phi * (G - Xs)
        if cr < 1.0:
            mask = rng.random((n, D)) < cr
            mask[np.arange(n), rng.integers(0, D, n)] = True
            Y = np.where(mask, Y, Xs)
        return np.clip(Y, lb, ub)

    while not ev.done:
        Y = move(X, X[_rand_other(rng, N)])                       # exploration
        FY = ev(Y)
        idx = np.where((FY > F) & (rng.random(N) < p))[0]          # exploitation
        if idx.size and not ev.done:
            Y2 = move(X[idx], xg); F2 = ev(Y2)
            Y[idx], FY[idx] = Y2, F2
            idx2 = idx[(F2 > F[idx]) & (rng.random(idx.size) < r)]   # randomisation
            if idx2.size and not ev.done:
                XR = lb + rng.random((idx2.size, D)) * (ub - lb)
                Y3 = move(X[idx2], XR); F3 = ev(Y3)
                Y[idx2], FY[idx2] = Y3, F3
        imp = FY < F
        X[imp], F[imp] = Y[imp], FY[imp]
        trials[imp] = 0; trials[~imp] += 1
        if limit > 0:
            s = np.where(trials > limit)[0]
            if s.size and not ev.done:
                X[s] = lb + rng.random((s.size, D)) * (ub - lb)
                F[s] = ev(X[s]); trials[s] = 0
        g = np.argmin(F)
        if F[g] < fg:
            xg, fg = X[g].copy(), F[g]


def pso(ev, D, lb, ub, rng, N=50, w=0.7298, c1=1.49618, c2=1.49618):
    X = lb + rng.random((N, D)) * (ub - lb)
    vmax = 0.2 * (ub - lb)
    V = rng.uniform(-vmax, vmax, (N, D))
    F = ev(X); P, FP = X.copy(), F.copy()
    g = np.argmin(FP)
    while not ev.done:
        V = w * V + c1 * rng.random((N, D)) * (P - X) + c2 * rng.random((N, D)) * (P[g] - X)
        V = np.clip(V, -vmax, vmax)
        X = np.clip(X + V, lb, ub)
        F = ev(X)
        imp = F < FP
        P[imp], FP[imp] = X[imp], F[imp]
        g = np.argmin(FP)


# ------------------------------------------------------------------ DE
def de(ev, D, lb, ub, rng, N=50, Fm=0.5, CR=0.9):
    X = lb + rng.random((N, D)) * (ub - lb)
    F = ev(X)
    while not ev.done:
        r = np.array([rng.choice(N - 1, 3, replace=False) for _ in range(N)])
        r = r + (r >= np.arange(N)[:, None])
        V = X[r[:, 0]] + Fm * (X[r[:, 1]] - X[r[:, 2]])
        mask = rng.random((N, D)) < CR
        mask[np.arange(N), rng.integers(0, D, N)] = True
        U = np.clip(np.where(mask, V, X), lb, ub)
        FU = ev(U)
        imp = FU <= F
        X[imp], F[imp] = U[imp], FU[imp]


def lshade(ev, D, lb, ub, rng, H=6, p=0.11, arc_rate=2.6):
    Ninit = 18 * D; Nmin = 4
    N = Ninit
    X = lb + rng.random((N, D)) * (ub - lb)
    F = ev(X)
    MF = np.full(H, 0.5); MCR = np.full(H, 0.5); k = 0
    A = np.empty((0, D))
    while not ev.done:
        ri = rng.integers(0, H, N)
        CR = np.where(MCR[ri] < 0, 0.0, np.clip(rng.normal(MCR[ri], 0.1), 0, 1))
        Fi = np.empty(N)
        for i in range(N):
            v = -1.0
            while v <= 0:
                v = MF[ri[i]] + 0.1 * np.tan(np.pi * (rng.random() - 0.5))
            Fi[i] = min(v, 1.0)
        order = np.argsort(F)
        npb = max(2, int(round(p * N)))
        pbest = X[order[rng.integers(0, npb, N)]]
        r1 = _rand_other(rng, N)
        pool = np.vstack([X, A]) if A.size else X
        r2 = rng.integers(0, pool.shape[0], N)
        clash = (r2 == np.arange(N)) | (r2 == r1)
        while clash.any():
            r2[clash] = rng.integers(0, pool.shape[0], clash.sum())
            clash = (r2 == np.arange(N)) | (r2 == r1)
        V = X + Fi[:, None] * (pbest - X) + Fi[:, None] * (X[r1] - pool[r2])
        V = np.where(V < lb, (X + lb) / 2, V); V = np.where(V > ub, (X + ub) / 2, V)
        mask = rng.random((N, D)) < CR[:, None]
        mask[np.arange(N), rng.integers(0, D, N)] = True
        U = np.where(mask, V, X)
        FU = ev(U)
        better = FU < F
        succ = better & np.isfinite(FU)
        if succ.any():
            A = np.vstack([A, X[succ]]) if A.size else X[succ].copy()
            dfit = np.abs(F[succ] - FU[succ]); wgt = dfit / dfit.sum()
            SF, SCR = Fi[succ], CR[succ]
            MF[k] = np.sum(wgt * SF ** 2) / np.sum(wgt * SF)
            MCR[k] = -1 if (MCR[k] < 0 or SCR.max() == 0) else np.sum(wgt * SCR ** 2) / np.sum(wgt * SCR)
            k = (k + 1) % H
        sel = FU <= F
        X[sel], F[sel] = U[sel], FU[sel]
        Nn = int(round((Nmin - Ninit) / ev.max * ev.nfe + Ninit))
        if Nn < N:
            keep = np.argsort(F)[:max(Nn, Nmin)]
            X, F = X[keep], F[keep]; N = X.shape[0]
        amax = int(round(arc_rate * N))
        if A.shape[0] > amax:
            A = A[rng.choice(A.shape[0], amax, replace=False)]


def eftma(ev, D, lb, ub, rng):
    """EFTMA with its fixed configuration (see ftma2.eftma_config)."""
    from ftma2 import ftma2, eftma_config
    return ftma2(ev, D, lb, ub, rng, **eftma_config(D))


ALGOS = {"EFTMA": eftma, "FTMA": ftma, "PSO": pso, "DE": de, "L-SHADE": lshade}
