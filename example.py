"""Minimal example: minimise the 30-D Rastrigin function and a custom objective with NR-OBL."""
import numpy as np
from nrobl import Problem, nrobl, benchmarks as B

spec = B.classical("F9", dim=30)                      # Rastrigin
P = Problem(spec["func"], spec["lb"], spec["ub"], spec["dim"], max_fe=15000)
x, f = nrobl(P, N=30, rng=np.random.default_rng(0))
print("Rastrigin best f =", f)

# any vectorised objective f(X) with X of shape (n, d)
def my_obj(X):
    return np.sum((X - 3.0) ** 2, axis=1) + 10 * np.sum(np.abs(np.sin(X)), axis=1)

P = Problem(my_obj, lb=-10, ub=10, dim=10, max_fe=20000)
x, f = nrobl(P, N=30, rng=np.random.default_rng(1))
print("custom best f =", f, "at", np.round(x, 4))
