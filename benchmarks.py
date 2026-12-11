"""Benchmark suites.

* 23 classical functions (F1-F23): unimodal F1-F7, scalable multimodal F8-F13,
  fixed-dimension multimodal F14-F23 (Yao et al. 1999; Mirjalili et al.).
* IEEE CEC-2022 single-objective bound-constrained suite (via ``opfunu``).
* Seven constrained engineering design problems (static penalty).

All classical functions are vectorised: f(X) with X of shape (n, d).
"""
import numpy as np

# --------------------------------------------------------------------------
# Classical functions
# --------------------------------------------------------------------------

def F1(X):  # Sphere
    return np.sum(X ** 2, axis=1)


def F2(X):  # Schwefel 2.22
    A = np.abs(X)
    with np.errstate(over="ignore"):
        return np.sum(A, axis=1) + np.prod(A, axis=1)


def F3(X):  # Schwefel 1.2
    return np.sum(np.cumsum(X, axis=1) ** 2, axis=1)


def F4(X):  # Schwefel 2.21
    return np.max(np.abs(X), axis=1)


def F5(X):  # Rosenbrock
    return np.sum(100.0 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (X[:, :-1] - 1) ** 2, axis=1)


def F6(X):  # Step
    return np.sum(np.floor(X + 0.5) ** 2, axis=1)


_rng_noise = np.random.default_rng(12345)


def F7(X):  # Quartic with noise
    i = np.arange(1, X.shape[1] + 1)
    return np.sum(i * X ** 4, axis=1) + _rng_noise.random(X.shape[0])


def F8(X):  # Schwefel 2.26
    return np.sum(-X * np.sin(np.sqrt(np.abs(X))), axis=1)


def F9(X):  # Rastrigin
    return np.sum(X ** 2 - 10 * np.cos(2 * np.pi * X) + 10, axis=1)


def F10(X):  # Ackley
    d = X.shape[1]
    return (-20 * np.exp(-0.2 * np.sqrt(np.sum(X ** 2, axis=1) / d))
            - np.exp(np.sum(np.cos(2 * np.pi * X), axis=1) / d) + 20 + np.e)


def F11(X):  # Griewank
    i = np.sqrt(np.arange(1, X.shape[1] + 1))
    return np.sum(X ** 2, axis=1) / 4000 - np.prod(np.cos(X / i), axis=1) + 1


def _u(X, a, k, m):
    return (k * (X - a) ** m * (X > a) + k * (-X - a) ** m * (X < -a))


def F12(X):  # Penalized 1
    d = X.shape[1]
    Y = 1 + (X + 1) / 4
    t = (10 * np.sin(np.pi * Y[:, 0]) ** 2
         + np.sum((Y[:, :-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * Y[:, 1:]) ** 2), axis=1)
         + (Y[:, -1] - 1) ** 2)
    return np.pi / d * t + np.sum(_u(X, 10, 100, 4), axis=1)


def F13(X):  # Penalized 2
    t = (np.sin(3 * np.pi * X[:, 0]) ** 2
         + np.sum((X[:, :-1] - 1) ** 2 * (1 + np.sin(3 * np.pi * X[:, 1:]) ** 2), axis=1)
         + (X[:, -1] - 1) ** 2 * (1 + np.sin(2 * np.pi * X[:, -1]) ** 2))
    return 0.1 * t + np.sum(_u(X, 5, 100, 4), axis=1)


_aS = np.array([[-32, -16, 0, 16, 32] * 5,
                np.repeat([-32, -16, 0, 16, 32], 5)], dtype=float)


def F14(X):  # Shekel's foxholes
    j = np.arange(1, 26)
    s = np.sum((X[:, :, None] - _aS[None]) ** 6, axis=1)
    return 1.0 / (1 / 500 + np.sum(1.0 / (j + s), axis=1))


_aK = np.array([.1957, .1947, .1735, .16, .0844, .0627, .0456, .0342, .0323, .0235, .0246])
_bK = 1 / np.array([.25, .5, 1, 2, 4, 6, 8, 10, 12, 14, 16])


def F15(X):  # Kowalik
    x1, x2, x3, x4 = X[:, 0:1], X[:, 1:2], X[:, 2:3], X[:, 3:4]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = _aK - x1 * (_bK ** 2 + _bK * x2) / (_bK ** 2 + _bK * x3 + x4)
    return np.sum(r ** 2, axis=1)


def F16(X):  # Six-hump camel
    x, y = X[:, 0], X[:, 1]
    return 4 * x ** 2 - 2.1 * x ** 4 + x ** 6 / 3 + x * y - 4 * y ** 2 + 4 * y ** 4


def F17(X):  # Branin
    x, y = X[:, 0], X[:, 1]
    return (y - 5.1 / (4 * np.pi ** 2) * x ** 2 + 5 / np.pi * x - 6) ** 2 + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x) + 10


def F18(X):  # Goldstein-Price
    x, y = X[:, 0], X[:, 1]
    a = 1 + (x + y + 1) ** 2 * (19 - 14 * x + 3 * x ** 2 - 14 * y + 6 * x * y + 3 * y ** 2)
    b = 30 + (2 * x - 3 * y) ** 2 * (18 - 32 * x + 12 * x ** 2 + 48 * y - 36 * x * y + 27 * y ** 2)
    return a * b


_cH = np.array([1, 1.2, 3, 3.2])
_aH3 = np.array([[3, 10, 30], [.1, 10, 35], [3, 10, 30], [.1, 10, 35]])
_pH3 = np.array([[.3689, .117, .2673], [.4699, .4387, .747], [.1091, .8732, .5547], [.03815, .5743, .8828]])
_aH6 = np.array([[10, 3, 17, 3.5, 1.7, 8], [.05, 10, 17, .1, 8, 14], [3, 3.5, 1.7, 10, 17, 8], [17, 8, .05, 10, .1, 14]])
_pH6 = np.array([[.1312, .1696, .5569, .0124, .8283, .5886], [.2329, .4135, .8307, .3736, .1004, .9991],
                 [.2348, .1415, .3522, .2883, .3047, .6650], [.4047, .8828, .8732, .5743, .1091, .0381]])


def F19(X):  # Hartmann 3
    e = np.sum(_aH3[None] * (X[:, None, :] - _pH3[None]) ** 2, axis=2)
    return -np.sum(_cH * np.exp(-e), axis=1)


def F20(X):  # Hartmann 6
    e = np.sum(_aH6[None] * (X[:, None, :] - _pH6[None]) ** 2, axis=2)
    return -np.sum(_cH * np.exp(-e), axis=1)


_aSh = np.array([[4, 4, 4, 4], [1, 1, 1, 1], [8, 8, 8, 8], [6, 6, 6, 6], [3, 7, 3, 7],
                 [2, 9, 2, 9], [5, 5, 3, 3], [8, 1, 8, 1], [6, 2, 6, 2], [7, 3.6, 7, 3.6]], dtype=float)
_cSh = np.array([.1, .2, .2, .4, .4, .6, .3, .7, .5, .5])


def _shekel(X, m):
    d = np.sum((X[:, None, :] - _aSh[None, :m]) ** 2, axis=2) + _cSh[None, :m]
    return -np.sum(1.0 / d, axis=1)


def F21(X):
    return _shekel(X, 5)


def F22(X):
    return _shekel(X, 7)


def F23(X):
    return _shekel(X, 10)


# name, function, lb, ub, dim (None = scalable), f*, type
CLASSICAL = {
    "F1": ("Sphere", F1, -100, 100, None, 0.0, "U"),
    "F2": ("Schwefel 2.22", F2, -10, 10, None, 0.0, "U"),
    "F3": ("Schwefel 1.2", F3, -100, 100, None, 0.0, "U"),
    "F4": ("Schwefel 2.21", F4, -100, 100, None, 0.0, "U"),
    "F5": ("Rosenbrock", F5, -30, 30, None, 0.0, "U"),
    "F6": ("Step", F6, -100, 100, None, 0.0, "U"),
    "F7": ("Quartic + noise", F7, -1.28, 1.28, None, 0.0, "U"),
    "F8": ("Schwefel 2.26", F8, -500, 500, None, -418.9829, "M"),
    "F9": ("Rastrigin", F9, -5.12, 5.12, None, 0.0, "M"),
    "F10": ("Ackley", F10, -32, 32, None, 0.0, "M"),
    "F11": ("Griewank", F11, -600, 600, None, 0.0, "M"),
    "F12": ("Penalized 1", F12, -50, 50, None, 0.0, "M"),
    "F13": ("Penalized 2", F13, -50, 50, None, 0.0, "M"),
    "F14": ("Shekel foxholes", F14, -65.536, 65.536, 2, 0.998, "F"),
    "F15": ("Kowalik", F15, -5, 5, 4, 0.0003075, "F"),
    "F16": ("Six-hump camel", F16, -5, 5, 2, -1.0316, "F"),
    "F17": ("Branin", F17, -5, 5, 2, 0.398, "F"),
    "F18": ("Goldstein-Price", F18, -2, 2, 2, 3.0, "F"),
    "F19": ("Hartmann 3", F19, 0, 1, 3, -3.8628, "F"),
    "F20": ("Hartmann 6", F20, 0, 1, 6, -3.3224, "F"),
    "F21": ("Shekel 5", F21, 0, 10, 4, -10.1532, "F"),
    "F22": ("Shekel 7", F22, 0, 10, 4, -10.4029, "F"),
    "F23": ("Shekel 10", F23, 0, 10, 4, -10.5364, "F"),
}


def classical(fid, dim=30):
    name, f, lb, ub, d, fstar, typ = CLASSICAL[fid]
    d = dim if d is None else d
    fs = fstar * d if fid == "F8" else fstar
    return dict(name=name, func=f, lb=lb, ub=ub, dim=d, fstar=fs, type=typ)


# --------------------------------------------------------------------------
# CEC-2022
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# Correction of opfunu 1.0.1 modified Schwefel function.  For z > 500 the
# library uses (500 + fmod(|z|, 500)) instead of (500 - fmod(z, 500)) as in the
# official CEC C code, which yields values below the global optimum of every
# CEC-2020/2022 function that contains a Schwefel component.  We patch it here.
# --------------------------------------------------------------------------
def _modified_schwefel_func(x):
    z = np.array(x, dtype=float).ravel() + 4.209687462275036e+002
    nx = len(z)
    fx = np.zeros(nx)
    m1, m2 = z > 500, z < -500
    m3 = ~m1 & ~m2
    r1 = np.fmod(z[m1], 500)
    fx[m1] = -(500.0 - r1) * np.sin(np.sqrt(500.0 - r1)) + ((z[m1] - 500.0) / 100.0) ** 2 / nx
    r2 = np.fmod(np.abs(z[m2]), 500)
    fx[m2] = -(-500.0 + r2) * np.sin(np.sqrt(500.0 - r2)) + ((z[m2] + 500.0) / 100.0) ** 2 / nx
    fx[m3] = -z[m3] * np.sin(np.sqrt(np.abs(z[m3])))
    return np.sum(fx) + 4.189828872724338e+002 * nx


def patch_opfunu():
    import opfunu
    from opfunu.utils import operator
    operator.modified_schwefel_func = _modified_schwefel_func
    return opfunu


CEC2022_NAMES = {
    1: "Shifted & full rotated Zakharov", 2: "Shifted & full rotated Rosenbrock",
    3: "Shifted & full rotated expanded Schaffer f6", 4: "Shifted & rotated non-cont. Rastrigin",
    5: "Shifted & full rotated Levy", 6: "Hybrid function 1 (N=3)", 7: "Hybrid function 2 (N=6)",
    8: "Hybrid function 3 (N=5)", 9: "Composition function 1 (N=5)", 10: "Composition function 2 (N=4)",
    11: "Composition function 3 (N=5)", 12: "Composition function 4 (N=6)",
}
CEC2022_TYPE = {1: "Unimodal", 2: "Basic", 3: "Basic", 4: "Basic", 5: "Basic", 6: "Hybrid", 7: "Hybrid",
                8: "Hybrid", 9: "Composition", 10: "Composition", 11: "Composition", 12: "Composition"}


def cec2022(fid, dim=10):
    opfunu = patch_opfunu()
    obj = getattr(opfunu.cec_based.cec2022, f"F{fid}2022")(ndim=dim)

    def f(X):
        return np.array([obj.evaluate(x) for x in X])
    return dict(name=CEC2022_NAMES[fid], func=f, lb=-100, ub=100, dim=dim, fstar=float(obj.f_global),
                type=CEC2022_TYPE[fid])


# --------------------------------------------------------------------------
# Engineering design problems (all constraints normalised, g <= 0)
# --------------------------------------------------------------------------
PEN = 1e6


def _penal(f, G):
    G = np.maximum(0.0, np.column_stack(G))
    return f + PEN * np.sum(G, axis=1) + PEN * np.sum(G ** 2, axis=1)


def pressure_vessel(X):
    x1, x2, x3, x4 = X.T
    f = 0.6224 * x1 * x3 * x4 + 1.7781 * x2 * x3 ** 2 + 3.1661 * x1 ** 2 * x4 + 19.84 * x1 ** 2 * x3
    g1 = -x1 + 0.0193 * x3
    g2 = -x2 + 0.00954 * x3
    g3 = (-np.pi * x3 ** 2 * x4 - 4 / 3 * np.pi * x3 ** 3 + 1296000) / 1296000
    g4 = (x4 - 240) / 240
    return _penal(f, [g1, g2, g3, g4])


def spring(X):
    d, D, N = X.T
    f = (N + 2) * D * d ** 2
    g1 = 1 - D ** 3 * N / (71785 * d ** 4)
    g2 = (4 * D ** 2 - d * D) / (12566 * (D * d ** 3 - d ** 4)) + 1 / (5108 * d ** 2) - 1
    g3 = 1 - 140.45 * d / (D ** 2 * N)
    g4 = (D + d) / 1.5 - 1
    return _penal(f, [g1, g2, g3, g4])


def welded_beam(X):
    h, l, t, b = X.T
    P, L, E, G = 6000.0, 14.0, 30e6, 12e6
    tmax, smax, dmax = 13600.0, 30000.0, 0.25
    tau1 = P / (np.sqrt(2) * h * l)
    M = P * (L + l / 2)
    R = np.sqrt(l ** 2 / 4 + ((h + t) / 2) ** 2)
    J = 2 * (np.sqrt(2) * h * l * (l ** 2 / 12 + ((h + t) / 2) ** 2))
    tau2 = M * R / J
    tau = np.sqrt(tau1 ** 2 + 2 * tau1 * tau2 * l / (2 * R) + tau2 ** 2)
    sig = 6 * P * L / (b * t ** 2)
    delta = 4 * P * L ** 3 / (E * t ** 3 * b)
    Pc = 4.013 * E * np.sqrt(t ** 2 * b ** 6 / 36) / L ** 2 * (1 - t / (2 * L) * np.sqrt(E / (4 * G)))
    f = 1.10471 * h ** 2 * l + 0.04811 * t * b * (14 + l)
    g = [tau / tmax - 1, sig / smax - 1, h - b, (0.10471 * h ** 2 + 0.04811 * t * b * (14 + l)) / 5 - 1,
         (0.125 - h), delta / dmax - 1, 1 - Pc / P]
    return _penal(f, g)


def speed_reducer(X):
    x1, x2, x3, x4, x5, x6, x7 = X.T
    f = (0.7854 * x1 * x2 ** 2 * (3.3333 * x3 ** 2 + 14.9334 * x3 - 43.0934)
         - 1.508 * x1 * (x6 ** 2 + x7 ** 2) + 7.4777 * (x6 ** 3 + x7 ** 3) + 0.7854 * (x4 * x6 ** 2 + x5 * x7 ** 2))
    g = [27 / (x1 * x2 ** 2 * x3) - 1, 397.5 / (x1 * x2 ** 2 * x3 ** 2) - 1,
         1.93 * x4 ** 3 / (x2 * x3 * x6 ** 4) - 1, 1.93 * x5 ** 3 / (x2 * x3 * x7 ** 4) - 1,
         np.sqrt((745 * x4 / (x2 * x3)) ** 2 + 16.9e6) / (110 * x6 ** 3) - 1,
         np.sqrt((745 * x5 / (x2 * x3)) ** 2 + 157.5e6) / (85 * x7 ** 3) - 1,
         x2 * x3 / 40 - 1, 5 * x2 / x1 - 1, x1 / (12 * x2) - 1,
         (1.5 * x6 + 1.9) / x4 - 1, (1.1 * x7 + 1.9) / x5 - 1]
    return _penal(f, g)


def three_bar(X):
    x1, x2 = X.T
    L, P, s = 100.0, 2.0, 2.0
    f = (2 * np.sqrt(2) * x1 + x2) * L
    den = np.sqrt(2) * x1 ** 2 + 2 * x1 * x2
    g = [(np.sqrt(2) * x1 + x2) / den * P / s - 1, x2 / den * P / s - 1, 1 / (np.sqrt(2) * x2 + x1) * P / s - 1]
    return _penal(f, g)


def cantilever(X):
    f = 0.0624 * np.sum(X, axis=1)
    g = 61 / X[:, 0] ** 3 + 37 / X[:, 1] ** 3 + 19 / X[:, 2] ** 3 + 7 / X[:, 3] ** 3 + 1 / X[:, 4] ** 3 - 1
    return _penal(f, [g])


def gear_train(X):
    Y = np.round(X)
    return (1 / 6.931 - (Y[:, 2] * Y[:, 1]) / (Y[:, 0] * Y[:, 3])) ** 2


ENGINEERING = {
    "PVD": dict(name="Pressure vessel design", func=pressure_vessel, lb=[0, 0, 10, 10], ub=[99, 99, 200, 200],
                dim=4, vars=["Ts", "Th", "R", "L"], best_known=5885.3328),
    "TCSD": dict(name="Tension/compression spring", func=spring, lb=[0.05, 0.25, 2.0], ub=[2.0, 1.3, 15.0],
                 dim=3, vars=["d", "D", "N"], best_known=0.0126652),
    "WBD": dict(name="Welded beam design", func=welded_beam, lb=[0.1, 0.1, 0.1, 0.1], ub=[2, 10, 10, 2],
                dim=4, vars=["h", "l", "t", "b"], best_known=1.724852),
    "SRD": dict(name="Speed reducer design", func=speed_reducer, lb=[2.6, 0.7, 17, 7.3, 7.3, 2.9, 5.0],
                ub=[3.6, 0.8, 28, 8.3, 8.3, 3.9, 5.5], dim=7, vars=["b", "m", "z", "l1", "l2", "d1", "d2"],
                best_known=2994.4245),
    "TBTD": dict(name="Three-bar truss design", func=three_bar, lb=[0, 0], ub=[1, 1], dim=2,
                 vars=["A1", "A2"], best_known=263.8958),
    "CBD": dict(name="Cantilever beam design", func=cantilever, lb=[0.01] * 5, ub=[100] * 5, dim=5,
                vars=["x1", "x2", "x3", "x4", "x5"], best_known=1.339956),
    "GTD": dict(name="Gear train design", func=gear_train, lb=[12] * 4, ub=[60] * 4, dim=4,
                vars=["Ta", "Tb", "Td", "Tf"], best_known=2.7009e-12),
}
