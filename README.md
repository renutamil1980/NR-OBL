# NR-OBL — Nephropsis rosea Optimizer with Opposition-Based Learning

NR-OBL is a population-based metaheuristic inspired by the behaviour of the deep-sea
rosy lobsterette *Nephropsis rosea*, strengthened with Opposition-Based Learning (OBL).

| Behaviour | Search operator |
|---|---|
| Burrow dwelling | greedy burrow-return selection (memory) |
| Antennal chemosensing | self-adaptive current-to-pbest foraging with archive |
| Mating after the female moult | male-centred recombination along the male–female axis |
| Moulting (ecdysis) | elite Gaussian re-growth + segment-wise size change |
| Caridoid tail-flip escape | Lévy / quasi-opposite jumps of stagnated lobsters |
| Probing the opposite side | OBL initialisation, quasi-opposition / quasi-reflection jumping, elite opposite probe |

## Repository layout
```
nrobl/
  core.py           Problem wrapper (identical FE budget, bounds, convergence log), Lévy flight
  nrobl.py          NR-OBL algorithm + ablation variants
  competitors.py    RIME, COA, OOA, WaOA (2023), BKA, HOA, PO, SBOA (2024)
  benchmarks.py     23 classical functions, CEC-2022 wrapper, 7 engineering problems
experiments/
  run_benchmarks.py              classical / cec2020 / cec2022 / scal100 / scal500 / engineering
  run_ablation_sensitivity.py    ablation, Jr/p/N sensitivity, diversity traces
  run_qualitative.py             2-D search-history runs
  make_concept_figures.py        behaviour map, OBL illustration, flowchart, operators
  make_qualitative_figures.py    qualitative figures
  make_results.py                statistics (Wilcoxon, Friedman, Nemenyi), tables, result figures
  build_manuscript.py            assembles the IMRaD Word manuscript
  run_all.sh                     full pipeline
example.py                       minimal usage
```

## Installation
```bash
pip install -r requirements.txt
```

## Quick start
```python
import numpy as np
from nrobl import Problem, nrobl, benchmarks as B
spec = B.classical("F9", dim=30)
P = Problem(spec["func"], spec["lb"], spec["ub"], spec["dim"], max_fe=15000)
best_x, best_f = nrobl(P, N=30, rng=np.random.default_rng(0))
```
Objectives must be vectorised: `f(X)` receives an `(n, d)` array and returns `(n,)` values.

## Reproducing the paper
```bash
bash experiments/run_all.sh                 # ~2 h on 2 cores (30 runs, 15,000 FEs)
python experiments/make_concept_figures.py
python experiments/make_qualitative_figures.py
python experiments/make_results.py
python experiments/build_manuscript.py
```
Default settings: N = 30, MaxFE = 15,000, 30 independent runs, Jr = 0.5, p = 0.1.
CEC functions are evaluated with `opfunu==1.0.1`; `nrobl.benchmarks.patch_opfunu()` corrects the
library's modified-Schwefel component (otherwise values below the known optimum are returned).

## Citation
If you use this code, please cite the accompanying article (details to be added after publication).

## License
MIT
