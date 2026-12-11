"""Eight recent (2023-2024) metaheuristics used as competitors.

Each optimiser is re-implemented from the update equations reported in its
original publication and uses the parameter values recommended there.  All
algorithms share the same :class:`~nrobl.core.Problem` interface, so they are
compared under an identical function-evaluation budget.

References
----------
RIME  : Su H. et al., Neurocomputing 532 (2023) 183-214.
COA   : Dehghani M. et al., Knowledge-Based Systems 259 (2023) 110011.
OOA   : Dehghani M., Trojovsky P., Front. Mech. Eng. 8 (2023) 1126450.
WaOA  : Trojovsky P., Dehghani M., Scientific Reports 13 (2023) 8775.
BKA   : Wang J. et al., Artificial Intelligence Review 57 (2024) 98.
HOA   : Oladejo S.O. et al., Knowledge-Based Systems 296 (2024) 111880.
PO    : Lian J. et al., Computers in Biology and Medicine 172 (2024) 108064.
SBOA  : Fu Y. et al., Artificial Intelligence Review 57 (2024) 123.
"""
import numpy as np
from .core import levy, greedy, rand_index_excluding


def _init(P, N, rng):
    X = P.random_pop(N, rng)
    return X, P(X)


# ----------------------------------------------------------------- RIME 2023
def rime(P, N=30, rng=None, w=5):
    rng = rng or np.random.default_rng()
    X, fit = _init(P, N, rng)
    d = P.dim
    while not P.done:
        frac = P.fe / P.max_fe
        best = P.best_x
        factor = (rng.random() - 0.5) * 2 * np.cos(np.pi * P.fe / (P.max_fe / 10)) * \
            (1 - np.round(P.fe * w / P.max_fe) / w)
        E = np.sqrt(frac)
        Xn = X.copy()
        nr = fit / (np.linalg.norm(fit) + 1e-300)
        soft = rng.random((N, d)) < E
        Xn[soft] = (np.broadcast_to(best, (N, d)) +
                    factor * ((P.ub - P.lb) * rng.random((N, d)) + P.lb))[soft]
        hard = rng.random((N, d)) < nr[:, None]
        Xn[hard] = np.broadcast_to(best, (N, d))[hard]
        fn = P(Xn)
        X, fit, _ = greedy(X, fit, P.clip(Xn), fn)
    return P.best_x, P.best_f


# ------------------------------------------------------------------ COA 2023
def coa(P, N=30, rng=None):
    rng = rng or np.random.default_rng()
    X, fit = _init(P, N, rng)
    d = P.dim
    t = 0
    while not P.done:
        t += 1
        iguana = P.best_x
        h = N // 2
        Xn = X.copy()
        I = rng.integers(1, 3, (h, 1))
        Xn[:h] = X[:h] + rng.random((h, d)) * (iguana - I * X[:h])
        ig = P.random_pop(1, rng)[0]
        fig = P(ig[None])[0]
        I2 = rng.integers(1, 3, (N - h, 1))
        R = rng.random((N - h, d))
        better = fig < fit[h:]
        Xn[h:] = np.where(better[:, None], X[h:] + R * (ig - I2 * X[h:]), X[h:] + R * (X[h:] - ig))
        fn = P(Xn)
        X, fit, _ = greedy(X, fit, P.clip(Xn), fn)
        if P.done:
            break
        lo, hi = P.lb / t, P.ub / t
        Xn = X + (1 - 2 * rng.random((N, d))) * (lo + rng.random((N, d)) * (hi - lo))
        fn = P(Xn)
        X, fit, _ = greedy(X, fit, P.clip(Xn), fn)
    return P.best_x, P.best_f


# ------------------------------------------------------------------ OOA 2023
def ooa(P, N=30, rng=None):
    rng = rng or np.random.default_rng()
    X, fit = _init(P, N, rng)
    d = P.dim
    t = 0
    while not P.done:
        t += 1
        Xn = X.copy()
        for i in range(N):
            cand = np.where(fit < fit[i])[0]
            pool = np.vstack([X[cand], P.best_x[None]]) if len(cand) else P.best_x[None]
            SF = pool[rng.integers(len(pool))]
            I = rng.integers(1, 3)
            Xn[i] = X[i] + rng.random(d) * (SF - I * X[i])
        fn = P(Xn)
        X, fit, _ = greedy(X, fit, P.clip(Xn), fn)
        if P.done:
            break
        Xn = X + (P.lb + rng.random((N, d)) * (P.ub - P.lb)) / t
        fn = P(Xn)
        X, fit, _ = greedy(X, fit, P.clip(Xn), fn)
    return P.best_x, P.best_f


# ----------------------------------------------------------------- WaOA 2023
def waoa(P, N=30, rng=None):
    rng = rng or np.random.default_rng()
    X, fit = _init(P, N, rng)
    d = P.dim
    t = 0
    while not P.done:
        t += 1
        SW = P.best_x
        I = rng.integers(1, 3, (N, 1))
        Xn = X + rng.random((N, d)) * (SW - I * X)                      # feeding
        fn = P(Xn)
        X, fit, _ = greedy(X, fit, P.clip(Xn), fn)
        if P.done:
            break
        k = rand_index_excluding(rng, N, np.arange(N))                  # migration
        R = rng.random((N, d))
        I = rng.integers(1, 3, (N, 1))
        Xn = np.where((fit[k] < fit)[:, None], X + R * (X[k] - I * X), X + R * (X - X[k]))
        fn = P(Xn)
        X, fit, _ = greedy(X, fit, P.clip(Xn), fn)
        if P.done:
            break
        lo, hi = P.lb / t, P.ub / t                                       # escaping
        Xn = X + (lo + (hi - rng.random((N, d)) * lo))
        fn = P(Xn)
        X, fit, _ = greedy(X, fit, P.clip(Xn), fn)
    return P.best_x, P.best_f


# ------------------------------------------------------------------ BKA 2024
def bka(P, N=30, rng=None, p=0.9):
    rng = rng or np.random.default_rng()
    X, fit = _init(P, N, rng)
    d = P.dim
    T = max(1, P.max_fe // (2 * N))
    t = 0
    while not P.done:
        t += 1
        n = 0.05 * np.exp(-2 * (t / T) ** 2)
        r = rng.random((N, 1))
        Xn = np.where(p < r, X + n * (1 + np.sin(r)) * X, X + n * (2 * rng.random((N, d)) - 1) * X)   # attack
        fn = P(Xn)
        X, fit, _ = greedy(X, fit, P.clip(Xn), fn)
        if P.done:
            break
        L = P.best_x                                                      # migration
        m = 2 * np.sin(rng.random((N, d)) + np.pi / 2)
        ri = rng.integers(0, N, N)
        C = np.tan((rng.random((N, 1)) - 0.5) * np.pi)   # one Cauchy value per kite
        Xn = np.where((fit < fit[ri])[:, None], X + C * (X - L), X + C * (L - m * X))
        fn = P(Xn)
        X, fit, _ = greedy(X, fit, P.clip(Xn), fn)
    return P.best_x, P.best_f


# ------------------------------------------------------------------ HOA 2024
def hoa(P, N=30, rng=None):
    rng = rng or np.random.default_rng()
    X, fit = _init(P, N, rng)
    d = P.dim
    while not P.done:
        best = X[np.argmin(fit)]
        theta = rng.integers(0, 51, (N, 1))
        s = np.tan(np.deg2rad(theta))
        SF = rng.integers(1, 3, (N, 1))
        vel = 6 * np.exp(-3.5 * np.abs(s + 0.05))
        Xn = X + vel + rng.random((N, d)) * (best - SF * X)
        fn = P(Xn)
        X, fit, _ = greedy(X, fit, P.clip(Xn), fn)
    return P.best_x, P.best_f


# ------------------------------------------------------------------- PO 2024
def po(P, N=30, rng=None):
    rng = rng or np.random.default_rng()
    X, fit = _init(P, N, rng)
    d = P.dim
    T = max(1, P.max_fe // N)
    t = 0
    while not P.done:
        t += 1
        a = t / T
        best = P.best_x
        mean = X.mean(axis=0)
        st = rng.integers(1, 5, N)
        Xn = X.copy()
        for i in range(N):
            if st[i] == 1:      # foraging
                Xn[i] = (X[i] - best) * levy(rng, d) + rng.random() * (1 - a) ** (2 * a) * mean
            elif st[i] == 2:    # staying
                Xn[i] = X[i] + best * levy(rng, d) + rng.normal() * (1 - a) * np.ones(d)
            elif st[i] == 3:    # communicating
                if rng.random() < 0.5:
                    Xn[i] = X[i] + 0.2 * rng.random() * (1 - a) * (X[i] - mean)
                else:
                    Xn[i] = X[i] + 0.2 * rng.random() * np.exp(-a / max(rng.random(), 1e-12))
            else:               # fear of strangers
                Xn[i] = (X[i] + rng.random() * np.cos(0.5 * np.pi * a) * (best - X[i])
                         - np.cos(rng.random() * np.pi) * a ** (2 / T) * (X[i] - best))
        Xn = P.clip(Xn)
        fit = P(Xn)
        X = Xn
    return P.best_x, P.best_f


# ----------------------------------------------------------------- SBOA 2024
def sboa(P, N=30, rng=None):
    rng = rng or np.random.default_rng()
    X, fit = _init(P, N, rng)
    d = P.dim
    T = max(1, P.max_fe // (2 * N))
    t = 0
    while not P.done:
        t += 1
        a = t / T
        best = P.best_x
        if t < T / 3:
            r1 = rng.integers(0, N, N)
            r2 = rng.integers(0, N, N)
            Xn = X + (X[r1] - X[r2]) * rng.random((N, d))
        elif t < 2 * T / 3:
            RB = rng.normal(size=(N, d))
            Xn = best + np.exp(a ** 4) * (RB - 0.5) * (best - X)
        else:
            RL = 0.5 * levy(rng, (N, d))
            Xn = best + (1 - a) ** (2 * a) * X * RL
        fn = P(Xn)
        X, fit, _ = greedy(X, fit, P.clip(Xn), fn)
        if P.done:
            break
        r = rng.random((N, 1))
        RB = rng.random((N, d))
        Xr = P.random_pop(N, rng)
        K = np.round(1 + rng.random((N, 1)))
        Xn = np.where(r < 0.5, best + (2 * RB - 1) * (1 - a) ** 2 * X, X + rng.random((N, d)) * (Xr - K * X))
        fn = P(Xn)
        X, fit, _ = greedy(X, fit, P.clip(Xn), fn)
    return P.best_x, P.best_f


COMPETITORS = {
    "RIME": rime, "COA": coa, "OOA": ooa, "WaOA": waoa,
    "BKA": bka, "HOA": hoa, "PO": po, "SBOA": sboa,
}

COMPETITOR_INFO = {
    "RIME": ("Rime optimization algorithm", "Su et al.", 2023, "Physics (rime-ice growth)", "Neurocomputing"),
    "COA": ("Coati optimization algorithm", "Dehghani et al.", 2023, "Swarm (coati hunting/escaping)", "Knowledge-Based Systems"),
    "OOA": ("Osprey optimization algorithm", "Dehghani & Trojovsky", 2023, "Swarm (osprey fishing)", "Frontiers in Mechanical Engineering"),
    "WaOA": ("Walrus optimization algorithm", "Trojovsky & Dehghani", 2023, "Swarm (walrus feeding/migration)", "Scientific Reports"),
    "BKA": ("Black-winged kite algorithm", "Wang et al.", 2024, "Swarm (kite attack/migration)", "Artificial Intelligence Review"),
    "HOA": ("Hiking optimization algorithm", "Oladejo et al.", 2024, "Human (Tobler hiking function)", "Knowledge-Based Systems"),
    "PO": ("Parrot optimizer", "Lian et al.", 2024, "Swarm (parrot behaviours)", "Computers in Biology and Medicine"),
    "SBOA": ("Secretary bird optimization algorithm", "Fu et al.", 2024, "Swarm (secretary bird hunting/escape)", "Artificial Intelligence Review"),
}
