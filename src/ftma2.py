"""FTMA family: the generic search routine behind FTMA and EFTMA.

ftma2(ev, D, lb, ub, rng, **opts)   (batch, generation-synchronous)

The sequential cascade of FTMA is kept in every variant:
    exploration -> (if no improvement, prob p) exploitation
                -> (if no improvement, prob r) randomisation
Options
  step    : 'dim' -> phi drawn per dimension, U(a, b)        
            'vec' -> one phi per individual (rotation-friendly)
  explore : 'toward' -> x_i + phi (x_j - x_i)                  (FTMA)
            'diff'   -> x_i + phi/2 (x_j - x_k)               (DE-style difference)
  guide   : 'best'  -> exploitation towards the best solution  (FTMA)
            'pbest' -> towards a random one of the best pb*N
  adapt   : success-history memory (SHADE-like) for phi and CR
  N, Nmin : population; linear population size reduction if Nmin < N
  cr      : crossover rate (fixed when adapt is False)
  limit   : stagnation limit for scouts (None -> D*N/10; 0 disables)
"""
import numpy as np


def ftma2(ev, D, lb, ub, rng, N=50, Nmin=None, step="dim", explore="toward",
          guide="best", adapt=False, a=0.0, b=2.0, cr=0.5, p=0.7, r=0.7,
          limit=None, pb=0.1, H=6, q=0.5, n0_frac=None, n0_min=10, n0_probe=5):
    Nmin = N if Nmin is None else Nmin
    limit = (D * N // 10) if limit is None else limit
    if n0_frac is None:
        X = lb + rng.random((N, D)) * (ub - lb)
        F = ev(X)
    else:
        # cost-aware initial population: evaluate a small probe, measure the share of the
        # budget used per evaluation, and size the population so that its evaluation uses
        # about n0_frac of the budget (between n0_min and the nominal N)
        k = min(n0_probe, N)
        X = lb + rng.random((k, D)) * (ub - lb)
        F = ev(X)
        ev.done                                   # refresh the consumed share
        per = max(ev.nfe / ev.max, 1e-12) / k
        N = int(np.clip(round(n0_frac / per), max(n0_min, k), N))
        if N > k:
            XR = lb + rng.random((N - k, D)) * (ub - lb)
            X = np.vstack([X, XR])
            F = np.concatenate([F, ev(XR)])
    Ninit = N
    try:
        ev.n0 = N                                 # recorded for reporting
    except AttributeError:
        pass
    trials = np.zeros(N, int)
    g = np.argmin(F); xg, fg = X[g].copy(), F[g]
    MS = np.full(H, 1.0); MC = np.full(H, cr); k = 0
    qv = q                                   # probability of a whole-vector step

    while not ev.done:
        N = X.shape[0]
        # ---- parameters for this generation
        if adapt:
            ri = rng.integers(0, H, N)
            S = MS[ri] + 0.1 * np.tan(np.pi * (rng.random(N) - 0.5))
            bad = S <= 0
            while bad.any():
                S[bad] = MS[ri[bad]] + 0.1 * np.tan(np.pi * (rng.random(bad.sum()) - 0.5))
                bad = S <= 0
            S = np.minimum(S, 2.0)
            CR = np.clip(rng.normal(MC[ri], 0.1), 0.0, 1.0)
        else:
            S = None
            CR = np.full(N, cr)
        if step in ("mix", "mixadapt"):
            V = rng.random(N) < qv               # True -> whole-vector phi
        else:
            V = np.full(N, step == "vec")

        def coef(n, rows):
            if adapt:
                if step == "vec":
                    return S[rows][:, None] * np.ones((n, D))
                return S[rows][:, None] * rng.random((n, D)) * 2   # mean S per dim
            c = a + (b - a) * rng.random((n, D))
            v = V[rows]
            c[v] = (a + (b - a) * rng.random((v.sum(), 1))) * np.ones((1, D))
            return c

        def mix(Y, Xs, rows):
            n = Y.shape[0]
            m = rng.random((n, D)) < CR[rows][:, None]
            m[np.arange(n), rng.integers(0, D, n)] = True
            return np.clip(np.where(m, Y, Xs), lb, ub)

        rows = np.arange(N)
        # ---- exploration
        j = rng.integers(0, N - 1, N); j = j + (j >= rows)
        if explore == "diff":
            kk = rng.integers(0, N - 2, N)
            kk = kk + (kk >= np.minimum(rows, j)); kk = kk + (kk >= np.maximum(rows, j))
            Y = X + 0.5 * coef(N, rows) * (X[j] - X[kk])
        else:
            Y = X + coef(N, rows) * (X[j] - X)
        Y = mix(Y, X, rows)
        FY = ev(Y)
        # ---- exploitation
        idx = np.where((FY > F) & (rng.random(N) < p))[0]
        if idx.size and not ev.done:
            if guide == "pbest":
                top = np.argsort(F)[:max(2, int(round(pb * N)))]
                G = X[top[rng.integers(0, top.size, idx.size)]]
            else:
                G = np.broadcast_to(xg, (idx.size, D))
            Y2 = mix(X[idx] + coef(idx.size, idx) * (G - X[idx]), X[idx], idx)
            F2 = ev(Y2)
            Y[idx], FY[idx] = Y2, F2
            # ---- randomisation
            idx2 = idx[(F2 > F[idx]) & (rng.random(idx.size) < r)]
            if idx2.size and not ev.done:
                XR = lb + rng.random((idx2.size, D)) * (ub - lb)
                Y3 = mix(X[idx2] + coef(idx2.size, idx2) * (XR - X[idx2]), X[idx2], idx2)
                F3 = ev(Y3)
                Y[idx2], FY[idx2] = Y3, F3
        # ---- selection and memory update
        imp = FY < F
        if adapt and imp.any():
            w = (F[imp] - FY[imp]); w = w / w.sum()
            s, c = S[imp], CR[imp]
            MS[k] = np.sum(w * s ** 2) / np.sum(w * s)
            MC[k] = np.sum(w * c ** 2) / np.sum(w * c) if c.max() > 0 else 0.0
            k = (k + 1) % H
        if step == "mixadapt":
            sv = imp[V].mean() if V.any() else 0.0
            sd = imp[~V].mean() if (~V).any() else 0.0
            if sv + sd > 0:
                qv = float(np.clip(0.9 * qv + 0.1 * sv / (sv + sd), 0.1, 0.9))
        X[imp], F[imp] = Y[imp], FY[imp]
        trials[imp] = 0; trials[~imp] += 1
        # ---- scouts
        if limit > 0:
            sidx = np.where(trials > limit)[0]
            if sidx.size and not ev.done:
                X[sidx] = lb + rng.random((sidx.size, D)) * (ub - lb)
                F[sidx] = ev(X[sidx]); trials[sidx] = 0
        g = np.argmin(F)
        if F[g] < fg:
            xg, fg = X[g].copy(), F[g]
        # ---- linear population size reduction
        if Nmin < Ninit:
            Nn = max(Nmin, int(round(Ninit + (Nmin - Ninit) * ev.nfe / ev.max)))
            if Nn < X.shape[0]:
                keep = np.argsort(F)[:Nn]
                X, F, trials = X[keep], F[keep], trials[keep]


def eftma_ls_config(D):
    """EFTMA as used on the combinatorial problems (paper: "EFTMA"; code and results: "EFTMA-50L"):
    all EFTMA settings, but an initial population of 50 reduced linearly to 4, because each
    evaluation contains a local search."""
    return dict(eftma_config(D), N=50, Nmin=4)


def eftma_a_config(D, n0_frac=0.05):
    """EFTMA with the cost-aware initial population (all other settings as in eftma_config)."""
    return dict(eftma_config(D), n0_frac=n0_frac)


def eftma_config(D):
    """EFTMA as used in the paper: one phi ~ U(0, 2) per solution, difference exploration,
    p-best guide (top 10 %), binomial crossover CR = 0.5, p = r = 0.7, scouts after 5D
    failed generations, linear population size reduction from 10D to 4."""
    return dict(step="vec", explore="diff", guide="pbest", N=10 * D, Nmin=4, limit=5 * D)


# One-at-a-time sensitivity variants of EFTMA (CEC2017, D = 10)
SENSITIVITY = {"EFTMA": eftma_config}
for _v in (0.3, 0.5, 0.9):
    SENSITIVITY[f"p={_v}"] = (lambda v: lambda D: dict(eftma_config(D), p=v))(_v)
    SENSITIVITY[f"r={_v}"] = (lambda v: lambda D: dict(eftma_config(D), r=v))(_v)
SENSITIVITY["limit/2"] = lambda D: dict(eftma_config(D), limit=D * 25 // 10)
SENSITIVITY["limit*2"] = lambda D: dict(eftma_config(D), limit=10 * D)
SENSITIVITY["no-scout"] = lambda D: dict(eftma_config(D), limit=0)
