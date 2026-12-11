"""Core utilities: budget-controlled problem wrapper and shared operators.

Every optimiser in this package interacts with the objective only through
:class:`Problem`, which enforces an identical function-evaluation (FE) budget,
clips candidates to the box constraints and records the best-so-far
convergence curve.  This guarantees a fair comparison between algorithms
that consume a different number of evaluations per iteration.
"""
import math
import numpy as np


class Problem:
    """Budget-limited, vectorised objective wrapper.

    Parameters
    ----------
    func : callable
        Maps an (n, d) array to an (n,) array of objective values.
    lb, ub : float or array-like
        Lower / upper bounds.
    dim : int
        Problem dimension.
    max_fe : int
        Maximum number of function evaluations.
    record_history : bool
        Store every evaluated population (used for qualitative plots).
    """

    def __init__(self, func, lb, ub, dim, max_fe, record_history=False):
        self.func = func
        self.dim = int(dim)
        self.lb = np.broadcast_to(np.asarray(lb, dtype=float), (self.dim,)).copy()
        self.ub = np.broadcast_to(np.asarray(ub, dtype=float), (self.dim,)).copy()
        self.max_fe = int(max_fe)
        self.fe = 0
        self.best_f = np.inf
        self.best_x = None
        self.curve_fe = []
        self.curve_f = []
        self.record_history = record_history
        self.history = []          # list of (fe, X) snapshots
        self.mean_fit = []         # mean fitness of each evaluated batch

    @property
    def done(self):
        return self.fe >= self.max_fe

    def clip(self, X):
        return np.clip(X, self.lb, self.ub)

    def __call__(self, X):
        X = np.atleast_2d(X)
        X = self.clip(X)
        n = X.shape[0]
        out = np.full(n, np.inf)
        k = min(n, self.max_fe - self.fe)
        if k <= 0:
            return out
        vals = np.asarray(self.func(X[:k]), dtype=float).reshape(-1)
        vals = np.where(np.isfinite(vals), vals, 1e300)
        out[:k] = vals
        self.fe += k
        j = int(np.argmin(vals))
        if vals[j] < self.best_f:
            self.best_f = float(vals[j])
            self.best_x = X[j].copy()
        self.curve_fe.append(self.fe)
        self.curve_f.append(self.best_f)
        if self.record_history:
            self.history.append((self.fe, X[:k].copy()))
            self.mean_fit.append((self.fe, float(np.mean(vals))))
        return out

    def random_pop(self, n, rng):
        return self.lb + rng.random((n, self.dim)) * (self.ub - self.lb)

    def curve_on_grid(self, n_points=200):
        """Best-so-far value sampled on an evenly spaced FE grid."""
        grid = np.linspace(1, self.max_fe, n_points)
        fe = np.asarray(self.curve_fe)
        f = np.asarray(self.curve_f)
        idx = np.searchsorted(fe, grid, side="left")
        idx = np.clip(idx, 0, len(f) - 1)
        return grid, f[idx]


def levy(rng, size, beta=1.5):
    """Mantegna's algorithm for Levy-stable steps."""
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
             (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = rng.normal(0, sigma, size)
    v = rng.normal(0, 1, size)
    return u / np.abs(v) ** (1 / beta)


def greedy(X, fit, Xn, fn):
    """Keep the better of parent / child row-wise (minimisation)."""
    m = fn < fit
    X = X.copy()
    fit = fit.copy()
    X[m] = Xn[m]
    fit[m] = fn[m]
    return X, fit, m


def rand_index_excluding(rng, n, exclude):
    """For every i, a random index in [0, n) different from exclude[i]."""
    r = rng.integers(0, n - 1, size=len(exclude))
    r = r + (r >= exclude)
    return r
