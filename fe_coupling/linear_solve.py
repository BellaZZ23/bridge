"""
fe_coupling/linear_solve.py
===========================
The shared linear solve now lives in trabecular/fe/common.py. This file only
re-exports it so existing imports keep working.
"""
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from trabecular.fe.common import (          # noqa: E402,F401
    DIRECT_MAX_DOFS,
    PCG_RTOL,
    last_solve_info,
    solve_linear,
)
