"""Micro-FE driven by prescribed boundary displacements (loaded case study)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))


def test_linear_boundary_field_is_reproduced_inside():
    # a homogeneous linear displacement field is an exact elastic solution:
    # prescribing it on the faces must give it back at every interior node
    from porcine_case_fe import solve_dirichlet
    G = np.array([[-0.004, 0.001, 0.0], [0.0, 0.002, 0.0005], [0.001, 0.0, 0.002]])

    def bc(p):
        return p @ G.T

    pts, U, n_el, n_face = solve_dirichlet(np.ones((8, 7, 6), bool), bc)
    assert n_el == 8 * 7 * 6 and n_face > 0
    assert np.allclose(U, pts @ G.T, atol=1e-8)


def test_largest_piece_only_and_porous_mask_runs():
    from porcine_case_fe import solve_dirichlet
    rng = np.random.default_rng(0)
    from scipy import ndimage as ndi
    m = ndi.gaussian_filter(rng.standard_normal((16, 16, 16)), 1.5) > -0.2
    m[0, 0, 0] = True
    pts, U, n_el, _ = solve_dirichlet(m, lambda p: np.c_[-0.01 * p[:, 0], 0 * p[:, 1], 0 * p[:, 2]])
    assert n_el <= m.sum()
    # axial displacement stays between the values on the two end faces
    assert U[:, 0].min() >= -0.01 * 16 - 1e-6 and U[:, 0].max() <= 1e-6


def test_interpolation_of_a_dvc_grid():
    from porcine_case_dvc import interp
    axes = [np.arange(0, 50, 10.0)] * 3
    g = np.meshgrid(*axes, indexing="ij")
    u = np.stack([0.01 * g[0], -0.02 * g[1], 0.03 * g[2]])
    pts = np.array([[5.0, 15.0, 25.0], [33.3, 2.2, 40.0]])
    assert np.allclose(interp(u, axes, pts), pts * np.array([0.01, -0.02, 0.03]))
