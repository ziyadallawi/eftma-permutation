"""Vectorised CEC2017 suite, mirroring opfunu 1.0.1 (cec_based/cec2017.py).

Evaluates a whole population X (m x D) in one call. Parameters (shift
vectors, rotation matrices, shuffles, lambdas, sigmas, biases) are taken
from opfunu objects, and each function reproduces opfunu's evaluate() so
the two agree point by point (verified in tests/test_cec17v.py).

Numbering follows opfunu: F1..F29 (the official F2 is omitted, so opfunu
F2..F29 correspond to the official F3..F30). Error = f(x) - f_global.

Deviations from opfunu (bug fixes):
  1. modified Schwefel, branch z > 500: (500 - fmod(z, 500)) as in the
     official CEC C code; opfunu has (500 + ...), which makes F9 and every
     hybrid/composition containing Schwefel unbounded below the optimum.
  2. the elliptic function on a 1-dimensional
sub-component (F17 and F29 at D = 10) returns NaN in opfunu because of a
0/0 exponent; here the exponent is taken as 0 (i.e. x^2).
"""
import warnings
import numpy as np
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from opfunu.cec_based import cec2017 as C

PI = np.pi


# ------------------------------------------------------------ operators (rows)
def bent_cigar(X):   return X[:, 0] ** 2 + 1e6 * np.sum(X[:, 1:] ** 2, axis=1)
def discus(X):       return 1e6 * X[:, 0] ** 2 + np.sum(X[:, 1:] ** 2, axis=1)
def sphere(X):       return np.sum(X ** 2, axis=1)


def zakharov(X):
    s = np.sum(0.5 * X, axis=1)
    return np.sum(X ** 2, axis=1) + s ** 2 + s ** 4


def rosenbrock(X, shift=0.0):
    X = X + shift
    return np.sum(100 * (X[:, :-1] ** 2 - X[:, 1:]) ** 2 + (X[:, :-1] - 1) ** 2, axis=1)


def rastrigin(X):
    return np.sum(X ** 2 - 10 * np.cos(2 * PI * X) + 10, axis=1)


def griewank(X):
    n = X.shape[1]
    return np.sum(X ** 2, axis=1) / 4000 - np.prod(np.cos(X / np.sqrt(np.arange(1, n + 1))), axis=1) + 1


def ackley(X):
    n = X.shape[1]
    return (-20 * np.exp(-0.2 * np.sqrt(np.sum(X ** 2, axis=1) / n))
            - np.exp(np.sum(np.cos(2 * PI * X), axis=1) / n) + 20 + np.e)


def elliptic(X):
    n = X.shape[1]
    e = 6.0 * np.arange(n) / (n - 1) if n > 1 else np.zeros(1)
    return np.sum(10 ** e * X ** 2, axis=1)


def schaffer_f7(X):
    n = X.shape[1]
    t = X[:, :-1] ** 2 + X[:, 1:] ** 2
    r = np.sum(np.sqrt(t) * (np.sin(50.0 * t ** 0.2) + 1), axis=1)
    return (r / (n - 1)) ** 2


def lunacek(X, miu0=2.5, d=1.0, shift=0.0):
    X = X + shift
    n = X.shape[1]
    s = 1.0 - 1.0 / (2 * np.sqrt(n + 20) - 8.2)
    miu1 = -np.sqrt((miu0 ** 2 - d) / s)
    t1 = np.sum((X - miu0) ** 2, axis=1)
    t2 = np.sum((X - miu1) ** 2, axis=1) * s + d * n
    return np.minimum(t1, t2) + 10 * (n - np.sum(np.cos(2 * PI * (X - miu0)), axis=1))


def _rounder(x, cond):
    t = 2 * x
    dec, inter = np.modf(t)
    t = np.where(t <= 0.0, inter - (dec >= 0.5), t)
    t = np.where(dec < 0.5, inter, t)
    t = np.where(dec >= 0.5, inter + 1, t)
    return np.where(cond < 0.5, x, t / 2)


def noncont_rastrigin(X):
    Y = _rounder(X, np.abs(X))
    return 2 * rastrigin(Y)   # opfunu sums rastrigin over (y, roll(y)) columns


def levy(X, shift=0.0):
    X = X + shift
    W = 1.0 + (X - 1.0) / 4
    t1 = np.sin(PI * W[:, 0]) ** 2 + (W[:, -1] - 1) ** 2 * (1 + np.sin(2 * PI * W[:, -1]) ** 2)
    t2 = np.sum((W[:, :-1] - 1) ** 2 * (1 + 10 * np.sin(PI * W[:, :-1] + 1) ** 2), axis=1)
    return t1 + t2


def mod_schwefel(X):
    Z = X + 4.209687462275036e+002
    n = X.shape[1]
    a = np.fmod(np.abs(Z), 500)
    with np.errstate(invalid="ignore"):
        # official CEC code: (500 - fmod(z,500)); opfunu 1.0.1 has (500 + ...), a sign bug
        f1 = -((500.0 - a) * np.sin(np.sqrt(500.0 - a)) - ((Z - 500.0) / 100.) ** 2 / n)
        f2 = -((-500.0 + a) * np.sin(np.sqrt(500.0 - a)) - ((Z + 500.0) / 100.) ** 2 / n)
        f3 = -(Z * np.sin(np.sqrt(np.abs(Z))))
    F = np.where(Z > 500, f1, np.where(Z < -500, f2, f3))
    return np.sum(F, axis=1) + 4.189828872724338e+002 * n


def happy_cat(X, shift=0.0):
    Z = X + shift
    n = X.shape[1]
    t1 = np.sum(Z, axis=1); t2 = np.sum(Z ** 2, axis=1)
    return np.abs(t2 - n) ** 0.25 + (0.5 * t2 + t1) / n + 0.5


def hgbat(X, shift=0.0):
    Z = X + shift
    n = X.shape[1]
    t1 = np.sum(Z, axis=1); t2 = np.sum(Z ** 2, axis=1)
    return np.abs(t2 ** 2 - t1 ** 2) ** 0.5 + (0.5 * t2 + t1) / n + 0.5


def _scaffer(a, b):
    s = a ** 2 + b ** 2
    return 0.5 + (np.sin(np.sqrt(s)) ** 2 - 0.5) / (1 + 0.001 * s) ** 2


def expanded_scaffer_f6(X):   # opfunu alias: rotated_expanded_scaffer_func
    return np.sum(_scaffer(X[:, :-1], X[:, 1:]), axis=1) + _scaffer(X[:, -1], X[:, 0])


def grie_rosen(X):
    Z = X + 1.0
    def g(a, b):
        t = 100.0 * (a * a - b) ** 2 + (a - 1.0) ** 2
        return t ** 2 / 4000.0 - np.cos(t) + 1.0
    return np.sum(g(Z[:, :-1], Z[:, 1:]), axis=1) + g(Z[:, -1], Z[:, 0])


_K = np.arange(0, 21)
_AK = 0.5 ** _K; _BK = 3.0 ** _K


def weierstrass_norm(X):
    n = X.shape[1]
    s = np.sum(_AK * np.cos(2 * PI * _BK * (X[:, :, None] + 0.5)), axis=(1, 2))
    c = n * np.sum(_AK * np.cos(PI * _BK))
    s0 = n * np.sum(_AK * np.cos(2 * PI * _BK * 0.5))
    return (s - c) - (s0 - c)


_J = 2.0 ** np.arange(1, 33)


def katsuura(X):
    n = X.shape[1]
    T = X[:, :, None] * _J
    tmp = np.sum(np.abs(T - np.round(T)) / _J, axis=2)
    return (np.prod((1 + np.arange(1, n + 1) * tmp) ** (10.0 / n ** 1.2), axis=1) - 1) * 10 / n ** 2


def _weight(D, sigma):
    n = D.shape[1]
    t = np.sum(D ** 2, axis=1)
    with np.errstate(divide="ignore"):
        w = np.where(t != 0, np.sqrt(1.0 / np.where(t != 0, t, 1)) * np.exp(-t / (2 * n * sigma ** 2)), 1e99)
    return w


# ------------------------------------------------------------ suite
class CEC17:
    """f = CEC17(fid, D); f(X) -> errors f(X) - f*, shape (m,)"""

    def __init__(self, fid, D):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.o = getattr(C, f"F{fid}2017")(ndim=D)
        self.fid, self.D = fid, D
        self.lb, self.ub = -100.0, 100.0
        self._build()

    def _build(self):
        o, D, fid = self.o, self.D, self.fid
        if fid <= 9:
            self.M, self.s = o.f_matrix, o.f_shift
        elif fid <= 19:
            self.M, self.s = o.f_matrix, o.f_shift
            n = o.n_funcs
            self.idx = [getattr(o, f"idx{k}") for k in range(1, n + 1)]
        else:
            self.S, self.MM = o.f_shift, o.f_matrix
            self.sig, self.lam, self.bias = o.xichmas, o.lamdas, o.bias
            if fid in (28, 29):
                self.subs = [_Hybrid(h) for h in (o.g0, o.g1, o.g2)]

    def __call__(self, X):
        X = np.atleast_2d(X)
        return self._eval(X)

    # -- helpers
    def _rot(self, X, M, s, rate=1.0):
        return ((X - s) * rate) @ M.T

    def _eval(self, X):
        fid = self.fid
        if fid <= 9:
            M, s = self.M, self.s
            if fid == 1: return bent_cigar(self._rot(X, M, s))
            if fid == 2: return zakharov(self._rot(X, M, s))
            if fid == 3: return rosenbrock(self._rot(X, M, s, 2.048 / 100), 1.0)
            if fid == 4: return rastrigin(self._rot(X, M, s))
            if fid == 5: return schaffer_f7(self._rot(X, M, s, 0.5 / 100))
            if fid == 6: return lunacek(self._rot(X, M, s, 600. / 100), shift=2.5)
            if fid == 7: return noncont_rastrigin(self._rot(X, M, s, 5.12 / 100))
            if fid == 8: return levy(self._rot(X, M, s, 5.12 / 100), 1.0)
            if fid == 9: return mod_schwefel(self._rot(X, M, s, 1000. / 100))
        if fid <= 19:
            return _hyb_eval(fid, self._rot(X, self.M, self.s), self.idx)
        return self._comp(X)

    def _comp(self, X):
        fid, D = self.fid, self.D
        S, MM, lam, bias, sig = self.S, self.MM, self.lam, self.bias, self.sig
        R = lambda k: MM[k * D:(k + 1) * D, :]
        def z(k, sk, rate=1.0, add=0.0):
            return ((X - S[sk]) * rate) @ R(k).T + add
        if fid == 20:
            g = [rosenbrock(z(0, 0, 2.048 / 100, 1)), elliptic(z(1, 1)), rastrigin(z(2, 2))]
        elif fid == 21:
            g = [rastrigin(z(0, 0)), griewank(z(1, 1)), mod_schwefel(1000 * (X - S[2]) / 100)]
        elif fid == 22:
            g = [rosenbrock(z(0, 0, 2.048 / 100, 1)), ackley(z(1, 1)), mod_schwefel(z(2, 2)), rastrigin(z(3, 3))]
        elif fid == 23:
            g = [ackley(z(0, 0)), elliptic(z(1, 1)), griewank(z(2, 2)), rastrigin(z(3, 3))]
        elif fid == 24:
            g = [rastrigin(z(0, 0)), happy_cat(z(1, 0)), ackley(z(2, 0)),
                 discus(z(3, 0)), rosenbrock(z(4, 0, 2.048 / 100, 1))]
        elif fid == 25:
            g = [expanded_scaffer_f6(z(0, 0, 1, 1)), mod_schwefel(z(1, 0, 10)), griewank(z(2, 0, 6)),
                 rosenbrock(z(3, 0, 2.048 / 100, 1)), rastrigin(z(4, 0))]
        elif fid == 26:
            g = [hgbat(z(0, 0, 0.05), -1.0), rastrigin(z(1, 0, 0.0512)), mod_schwefel(z(2, 0, 10)),
                 bent_cigar(z(3, 0)), elliptic(z(4, 0)), expanded_scaffer_f6(z(5, 0, 1, 1))]
        elif fid == 27:
            g = [ackley(z(0, 0)), griewank(z(1, 0, 6)), discus(z(2, 0)),
                 rosenbrock(z(3, 0, 2.048 / 100, 1)), happy_cat(z(4, 0, 0.05)), expanded_scaffer_f6(z(5, 0, 1, 1))]
        else:  # 28, 29
            g = [h(X) for h in self.subs]
        G = np.stack([lam[k] * g[k] + bias[k] for k in range(len(g))], axis=1)
        W = np.stack([_weight(X - S[k], sig[k]) for k in range(len(g))], axis=1)
        W = W / np.sum(W, axis=1, keepdims=True)
        return np.sum(W * G, axis=1)


def _hyb_eval(fid, Z, idx):
    p = [Z[:, i] for i in idx]
    if fid == 10: return zakharov(p[0]) + rosenbrock(p[1], 1.0) + rastrigin(p[2])
    if fid == 11: return elliptic(p[0]) + mod_schwefel(p[1]) + bent_cigar(p[2])
    if fid == 12: return bent_cigar(p[0]) + rosenbrock(p[1], 1.0) + lunacek(p[2], 2.5, 1.0, shift=2.5)
    if fid == 13: return elliptic(p[0]) + ackley(p[1]) + schaffer_f7(p[2]) + rastrigin(p[3])
    if fid == 14: return bent_cigar(p[0]) + hgbat(p[1], -1.0) + rastrigin(p[2]) + rosenbrock(p[3], 1.0)
    if fid == 15: return expanded_scaffer_f6(p[0]) + hgbat(p[1], -1.0) + rosenbrock(p[2], 1.0) + mod_schwefel(p[3])
    if fid == 16: return katsuura(p[0]) + ackley(p[1]) + grie_rosen(p[2]) + mod_schwefel(p[3]) + rastrigin(p[4])
    if fid == 17: return elliptic(p[0]) + ackley(p[1]) + rastrigin(p[2]) + hgbat(p[3], -1.0) + discus(p[4])
    if fid == 18: return bent_cigar(p[0]) + rastrigin(p[1]) + grie_rosen(p[2]) + weierstrass_norm(p[3]) + expanded_scaffer_f6(p[4])
    if fid == 19: return (happy_cat(p[0], -1.0) + katsuura(p[1]) + ackley(p[2]) + rastrigin(p[3])
                          + mod_schwefel(p[4]) + schaffer_f7(p[5]))
    raise ValueError(fid)


class _Hybrid:
    """Hybrid sub-function inside composition F28/F29 (bias 0)."""
    def __init__(self, h):
        self.fid = int(type(h).__name__[1:3])
        self.M, self.s = h.f_matrix, h.f_shift
        self.idx = [getattr(h, f"idx{k}") for k in range(1, h.n_funcs + 1)]

    def __call__(self, X):
        return _hyb_eval(self.fid, (X - self.s) @ self.M.T, self.idx)
