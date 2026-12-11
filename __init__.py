from .core import Problem
from .nrobl import nrobl, ABLATION_VARIANTS
from .competitors import COMPETITORS, COMPETITOR_INFO
from . import benchmarks

ALGORITHMS = {"NR-OBL": nrobl, **COMPETITORS}
