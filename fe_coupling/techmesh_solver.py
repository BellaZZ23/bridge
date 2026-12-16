"""
fe_coupling/techmesh_solver.py
==============================
The TechMesh solver now lives in one place, trabecular/fe/solver.py. This
file only re-exports it so existing imports keep working:

    from techmesh_solver import run_techmesh_analysis
"""
import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from trabecular.fe.solver import (          # noqa: E402,F401
    HAS_SKFEM,
    build_voxel_tet_mesh,
    grayscale_to_element_E,
    extract_element_strains,
    run_techmesh_analysis,
)

__all__ = [
    "HAS_SKFEM",
    "build_voxel_tet_mesh",
    "grayscale_to_element_E",
    "extract_element_strains",
    "run_techmesh_analysis",
]
