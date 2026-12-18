"""
Patch tests for the two micro-FE solvers.

These use cases with a known answer: a linear displacement field has a
constant strain, and a solid block under uniaxial load has an apparent
modulus equal to the material modulus. They catch mistakes in element
ordering, boundary conditions and strain extraction that a "does it run"
test cannot.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

skfem = pytest.importorskip("skfem")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "fe_coupling"))
sys.path.insert(0, str(ROOT / "scripts"))

import linear_solve                                              # noqa: E402
from trabecular.fe import common                                 # noqa: E402
import techmesh_solver as tet                                    # noqa: E402
from step3_generator_fe_coupling import (                        # noqa: E402
    bone_to_hex_mesh, compute_element_strains, run_fe_analysis,
)
from trabecular.fe import solver as pkg_tet                      # noqa: E402

E, NU, STRAIN, VOX = 10_000.0, 0.3, 0.01, 0.039


def _linear_field():
    rng = np.random.default_rng(0)
    grad = rng.normal(0.0, 0.01, (3, 3))        # du_i/dx_j, not symmetric
    return grad, 0.5 * (grad + grad.T)


def _block_with_notch():
    m = np.ones((4, 5, 6), dtype=np.uint8)
    m[0, 0, :2] = 0
    return m


@pytest.mark.parametrize("module", [tet, pkg_tet], ids=["fe_coupling", "package"])
def test_tet_strain_of_linear_field_is_exact(module):
    grad, eps = _linear_field()
    mesh = module.build_voxel_tet_mesh(_block_with_notch(), VOX)
    u = (mesh.p.T @ grad.T).ravel()
    s = module.extract_element_strains(mesh, u)
    for key, (i, j) in {"eps_xx": (0, 0), "eps_yy": (1, 1), "eps_zz": (2, 2),
                        "eps_xy": (0, 1), "eps_xz": (0, 2), "eps_yz": (1, 2)}.items():
        assert np.allclose(s[key], eps[i, j], atol=1e-12), key


def test_hex_strain_of_linear_field_is_exact():
    from skfem import Basis, ElementHex1, ElementVector
    grad, eps = _linear_field()
    mesh, _, _ = bone_to_hex_mesh(_block_with_notch(), VOX)
    basis = Basis(mesh, ElementVector(ElementHex1()))
    u = np.zeros(basis.N)
    for c in range(3):
        u[basis.nodal_dofs[c]] = (mesh.p.T @ grad.T)[:, c]
    s = compute_element_strains(mesh, basis, u, verbose=False)
    assert np.allclose(s["eps_xx"], eps[0, 0], atol=1e-12)
    assert np.allclose(s["eps_yy"], eps[1, 1], atol=1e-12)
    assert np.allclose(s["eps_zz"], eps[2, 2], atol=1e-12)
    # tensor shear, the same convention as the tetrahedral solver
    assert np.allclose(s["eps_xy"], eps[0, 1], atol=1e-12)
    assert np.allclose(s["eps_xz"], eps[0, 2], atol=1e-12)
    assert np.allclose(s["eps_yz"], eps[1, 2], atol=1e-12)


@pytest.mark.parametrize("load,sign", [("compression", -1.0), ("tension", 1.0)])
def test_hex_solid_block_recovers_material_modulus(load, sign):
    fe = run_fe_analysis(np.ones((8, 6, 6), dtype=np.uint8), VOX, load_type=load,
                         E_bone=E, nu=NU, applied_strain=STRAIN, verbose=False)
    assert fe["apparent_modulus"] == pytest.approx(E, rel=1e-6)
    s = fe["strain_field"]
    assert np.allclose(s["eps_zz"], sign * STRAIN, atol=1e-9)
    assert np.allclose(s["eps_xx"], -sign * NU * STRAIN, atol=1e-9)
    assert np.allclose(s["eps_yy"], -sign * NU * STRAIN, atol=1e-9)
    ux, uy, uz = fe["displacement"]
    assert np.abs(uz).max() == pytest.approx(STRAIN * 8 * VOX, rel=1e-9)


@pytest.mark.parametrize("module", [tet, pkg_tet], ids=["fe_coupling", "package"])
def test_tet_solid_column_is_loaded_along_z(module):
    # Ends are fully clamped, so a tall column is slightly stiffer than E
    # and approaches it as the column gets taller.
    fe = module.run_techmesh_analysis(np.ones((24, 5, 5), dtype=np.uint8), VOX,
                                      load_type="compression", E_bone=E, nu=NU,
                                      applied_strain=STRAIN, verbose=False)
    assert E <= fe["apparent_modulus"] <= 1.05 * E
    ux, uy, uz = fe["displacement"]
    assert np.abs(uz).max() == pytest.approx(STRAIN * 24 * VOX, rel=1e-9)
    assert np.abs(ux).max() < 0.2 * np.abs(uz).max()
    assert np.abs(uy).max() < 0.2 * np.abs(uz).max()
    assert np.mean(fe["strain_field"]["eps_zz"]) == pytest.approx(-STRAIN, rel=1e-6)


def test_tet_clamped_stiffening_falls_with_height():
    def modulus(nz):
        return tet.run_techmesh_analysis(
            np.ones((nz, 5, 5), dtype=np.uint8), VOX, load_type="compression",
            E_bone=E, nu=NU, applied_strain=STRAIN, verbose=False)["apparent_modulus"]
    short, tall = modulus(5), modulus(20)
    assert short > tall > E


@pytest.mark.parametrize("module", [tet, pkg_tet], ids=["fe_coupling", "package"])
def test_tet_torque_runs_and_twists_about_z(module):
    fe = module.run_techmesh_analysis(np.ones((10, 6, 6), dtype=np.uint8), VOX,
                                      load_type="torque", E_bone=E, nu=NU,
                                      applied_strain=STRAIN, verbose=False)
    ux, uy, uz = fe["displacement"]
    assert np.abs(ux).max() > 5 * np.abs(uz).max()
    assert np.abs(ux).max() == pytest.approx(np.abs(uy).max(), rel=1e-6)


def test_hex_torque_runs():
    fe = run_fe_analysis(np.ones((10, 6, 6), dtype=np.uint8), VOX, load_type="torque",
                         E_bone=E, nu=NU, applied_strain=STRAIN, verbose=False)
    assert fe["apparent_shear_modulus"] > 0
    assert abs(np.mean(fe["strain_field"]["eps_zz"])) < 1e-6


def _porous(seed=3):
    from scipy.ndimage import gaussian_filter, label
    rng = np.random.default_rng(seed)
    f = gaussian_filter(rng.standard_normal((16, 20, 20)), 2.0)
    m = f > np.quantile(f, 0.6)
    lab, _ = label(m)
    return (lab == np.bincount(lab.ravel())[1:].argmax() + 1).astype(np.uint8)


@pytest.mark.parametrize("solver", ["tet", "hex"])
def test_iterative_solve_matches_direct(monkeypatch, solver):
    monkeypatch.setenv("TRABECULAR_FE_RTOL", "1e-10")      # exactness check
    m = _porous()
    fn = tet.run_techmesh_analysis if solver == "tet" else run_fe_analysis

    def run(mode):
        monkeypatch.setenv("TRABECULAR_FE_SOLVER", mode)
        fe = fn(m, VOX, load_type="compression", E_bone=E, nu=NU,
                applied_strain=STRAIN, verbose=False)
        return fe, dict(linear_solve.last_solve_info)

    direct, info_d = run("direct")
    pcg, info_p = run("pcg")
    assert info_d["method"] == "direct" and info_p["method"] == "pcg"
    assert info_p["residual"] < 1e-8
    assert pcg["apparent_modulus"] == pytest.approx(direct["apparent_modulus"], rel=1e-7)
    for a, b in zip(direct["displacement"], pcg["displacement"]):
        assert np.allclose(a, b, atol=1e-8 * np.abs(direct["displacement"][2]).max())
    assert 0 < pcg["apparent_modulus"] < E * m.mean() * 1.01     # below the Voigt bound


def test_small_systems_use_the_direct_solver(monkeypatch):
    monkeypatch.delenv("TRABECULAR_FE_SOLVER", raising=False)
    m = np.ones((4, 4, 4), dtype=np.uint8)
    run_fe_analysis(m, VOX, verbose=False)
    assert linear_solve.last_solve_info["method"] == "direct"
    # the optional limits of a shared server: refuse large models, one at a time
    from trabecular.fe.limits import FELimitError, _turn
    monkeypatch.setenv("TRABECULAR_FE_ONE_AT_A_TIME", "1")
    monkeypatch.setenv("TRABECULAR_FE_MAX_VOXELS", "64")
    run_fe_analysis(m, VOX, verbose=False)
    monkeypatch.setenv("TRABECULAR_FE_MAX_VOXELS", "63")
    for solve in (run_fe_analysis, tet.run_techmesh_analysis):
        with pytest.raises(FELimitError, match="64 bone voxels"):
            solve(m, VOX, verbose=False)
    assert not _turn.locked()


# ── Shared pieces: strain measures, assembly, heterogeneous E, torque ────────

def test_equivalent_strain_definition():
    eps = 0.01
    # incompressible bar in uniaxial stress: equivalent strain = axial strain
    assert common.equivalent_strain(-eps / 2, -eps / 2, eps, 0, 0, 0) == pytest.approx(eps)
    # uniaxial stress with Poisson ratio nu: 2/3 (1 + nu) eps
    assert common.equivalent_strain(-NU * eps, -NU * eps, eps, 0, 0, 0) == pytest.approx(
        2.0 / 3.0 * (1 + NU) * eps)
    # pure shear, engineering shear gamma = 2 * tensor shear: gamma / sqrt(3)
    gamma = 0.02
    assert common.equivalent_strain(0, 0, 0, gamma / 2, 0, 0) == pytest.approx(gamma / np.sqrt(3))
    # hydrostatic strain has no equivalent strain
    assert common.equivalent_strain(eps, eps, eps, 0, 0, 0) == pytest.approx(0.0, abs=1e-15)


def test_max_principal_strain_matches_eigenvalues():
    rng = np.random.default_rng(1)
    c = rng.normal(0, 0.01, (6, 50))
    got = common.max_principal_strain(*c)
    for n in range(50):
        xx, yy, zz, xy, xz, yz = c[:, n]
        T = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        assert got[n] == pytest.approx(np.linalg.eigvalsh(T)[-1], abs=1e-14)


def test_both_solvers_report_the_same_strain_measures_for_a_linear_field():
    from skfem import Basis, ElementHex1, ElementVector
    grad, _ = _linear_field()
    m = _block_with_notch()
    tmesh = tet.build_voxel_tet_mesh(m, VOX)
    st = tet.extract_element_strains(tmesh, (tmesh.p.T @ grad.T).ravel())
    hmesh, _, _ = bone_to_hex_mesh(m, VOX)
    basis = Basis(hmesh, ElementVector(ElementHex1()))
    u = np.zeros(basis.N)
    for c in range(3):
        u[basis.nodal_dofs[c]] = (hmesh.p.T @ grad.T)[:, c]
    sh = compute_element_strains(hmesh, basis, u, verbose=False)
    for key in ("eps_xy", "eps_xz", "eps_yz", "eps_von_mises", "eps_max_principal"):
        assert np.allclose(st[key], st[key][0])
        assert np.allclose(sh[key], st[key][0], atol=1e-12), key


def _skfem_stiffness(mesh, basis, E_mod):
    from skfem import asm
    from skfem.models.elasticity import lame_parameters, linear_elasticity
    return asm(linear_elasticity(*lame_parameters(E_mod, NU)), basis)


@pytest.mark.parametrize("kind", ["hex", "tet"])
def test_fast_assembly_equals_scikit_fem_assembly(kind):
    from skfem import Basis, ElementHex1, ElementTetP1, ElementVector
    m = _porous()
    if kind == "hex":
        mesh, _, _ = bone_to_hex_mesh(m, VOX)
        basis, shapes = Basis(mesh, ElementVector(ElementHex1())), 1
    else:
        mesh = tet.build_voxel_tet_mesh(m, VOX)
        basis, shapes = Basis(mesh, ElementVector(ElementTetP1())), 6
    fast = common.assemble_elasticity(mesh, basis, NU, E, n_shapes=shapes)
    ref = _skfem_stiffness(mesh, basis, E)
    assert fast is not None
    assert abs(fast - ref).max() <= 1e-9 * abs(ref).max()


def test_fast_assembly_refuses_a_mesh_with_mixed_shapes():
    from skfem import Basis, ElementTetP1, ElementVector
    mesh = tet.build_voxel_tet_mesh(_porous(), VOX)
    basis = Basis(mesh, ElementVector(ElementTetP1()))
    # six different tetrahedra per voxel, so "one shape" must be rejected
    assert common.assemble_elasticity(mesh, basis, NU, E, n_shapes=1) is None


@pytest.mark.parametrize("solver", ["tet", "hex"])
def test_uniform_grayscale_gives_a_uniform_material(solver):
    m = _porous()
    fn = tet.run_techmesh_analysis if solver == "tet" else run_fe_analysis
    gray = np.full(m.shape, 255, dtype=np.uint8)
    homog = fn(m, VOX, E_bone=E, nu=NU, applied_strain=STRAIN, verbose=False)
    hetero = fn(m, VOX, E_bone=E, nu=NU, applied_strain=STRAIN, grayscale=gray, verbose=False)
    assert hetero["apparent_modulus"] == pytest.approx(homog["apparent_modulus"], rel=1e-9)


def test_hex_two_layer_column_behaves_like_springs_in_series():
    # Bottom half at full modulus, top half at a quarter (grey 1.0 and 0.5 of
    # the mean, squared). Two layers in series: E = 2 / (1/E1 + 1/E2).
    m = np.ones((12, 4, 4), dtype=np.uint8)
    gray = np.full(m.shape, 100.0)
    gray[6:] = 50.0
    mean = gray.mean()
    e1, e2 = E * (100.0 / mean) ** 2, E * (50.0 / mean) ** 2
    series = 2.0 / (1.0 / e1 + 1.0 / e2)
    fe = run_fe_analysis(m, VOX, E_bone=E, nu=NU, applied_strain=STRAIN,
                         grayscale=gray, verbose=False)
    assert fe["material_type"] == "heterogeneous"
    assert fe["apparent_modulus"] == pytest.approx(series, rel=0.02)
    s = fe["strain_field"]
    lower = s["centroids"][:, 2] < 6 * VOX
    assert abs(s["eps_zz"][~lower].mean()) > 3.0 * abs(s["eps_zz"][lower].mean())


def test_tet_softer_grayscale_gives_a_softer_specimen():
    m = _porous()
    bright = np.full(m.shape, 255, dtype=np.uint8)
    dim = np.full(m.shape, 128, dtype=np.uint8)
    stiff = tet.run_techmesh_analysis(m, VOX, E_bone=E, nu=NU, grayscale=bright, verbose=False)
    soft = tet.run_techmesh_analysis(m, VOX, E_bone=E, nu=NU, grayscale=dim, verbose=False)
    ratio = soft["apparent_modulus"] / stiff["apparent_modulus"]
    assert ratio == pytest.approx((128 / 255) ** 2, rel=1e-6)


def test_rect_torsion_constant():
    assert common.rect_torsion_constant(1.0, 1.0) == pytest.approx(0.1406, abs=5e-4)
    assert common.rect_torsion_constant(2.0, 1.0) == pytest.approx(0.229 * 2.0, rel=5e-3)
    assert common.rect_torsion_constant(1.0, 2.0) == common.rect_torsion_constant(2.0, 1.0)
    assert common.rect_torsion_constant(0.0, 1.0) == 0.0


def _torque_ratio(fn, n):
    fe = fn(np.ones((5 * n, n, n), dtype=np.uint8), VOX, load_type="torque",
            E_bone=E, nu=NU, applied_strain=STRAIN, verbose=False)
    return fe["apparent_shear_modulus"] / (E / (2 * (1 + NU)))


def test_hex_torque_on_a_solid_column_recovers_the_shear_modulus():
    # measured from the reaction torque; the flat-held ends make it a
    # little stiff
    assert 1.0 < _torque_ratio(run_fe_analysis, 6) < 1.05


def test_tet_torque_converges_to_the_shear_modulus_with_refinement():
    # Linear tetrahedra are stiff in torsion on a coarse mesh (about +18% at
    # 6 voxels across), and approach the material value as the mesh is refined.
    coarse = _torque_ratio(tet.run_techmesh_analysis, 5)
    fine = _torque_ratio(tet.run_techmesh_analysis, 10)
    assert 1.0 < fine < coarse
    assert fine < 1.08


@pytest.mark.parametrize("kind", ["hex", "tet"])
def test_light_numbering_matches_scikit_fem(kind):
    from skfem import Basis, ElementHex1, ElementTetP1, ElementVector
    m = _porous()
    if kind == "hex":
        mesh, _, _ = bone_to_hex_mesh(m, VOX)
        elem = ElementVector(ElementHex1())
    else:
        mesh = tet.build_voxel_tet_mesh(m, VOX)
        elem = ElementVector(ElementTetP1())
    full = Basis(mesh, elem)
    light = common.NodalDofs(mesh, elem)
    assert light.N == full.N
    assert np.array_equal(light.nodal_dofs, full.nodal_dofs)
    assert np.array_equal(light.element_dofs, full.element_dofs)
    assert np.array_equal(light.node_dofs([3, 5], 2), full.nodal_dofs[2][[3, 5]])
    assert np.array_equal(np.sort(light.node_dofs([3, 5])),
                          np.sort(full.nodal_dofs[:, [3, 5]].ravel()))


# ── Element results on the voxel grid ────────────────────────────────────────

@pytest.mark.parametrize("solver", ["tet", "hex"])
def test_strain_lands_in_the_voxel_it_belongs_to(solver):
    m = _porous()
    if solver == "tet":
        mesh = tet.build_voxel_tet_mesh(m, VOX)
        centroids = mesh.p[:, mesh.t].mean(axis=1).T
    else:
        mesh, _, _ = bone_to_hex_mesh(m, VOX)
        centroids = mesh.p[:, mesh.t].mean(axis=1).T
    # give every element the (unique) number of the voxel it sits in
    i = np.floor(centroids[:, 0] / VOX + 1e-9).astype(int)
    j = np.floor(centroids[:, 1] / VOX + 1e-9).astype(int)
    k = np.floor(centroids[:, 2] / VOX + 1e-9).astype(int)
    nz, ny, nx = m.shape
    field = {"centroids": centroids, "tag": ((k * ny + j) * nx + i + 1).astype(float)}
    vol = common.strain_to_voxels(field, m.shape, VOX, "tag")
    expected = np.where(m > 0, np.arange(1, m.size + 1).reshape(m.shape), 0)
    assert np.array_equal(vol, expected)          # every bone voxel filled, none shifted
    layer = 5
    sl = common.strain_to_slice(field["tag"], centroids, nx, ny, VOX, (layer + 0.5) * VOX)
    assert sl.shape == (nx, ny)
    assert np.array_equal(np.nan_to_num(sl), expected[layer].T)
    # a strain map solved on every 2nd voxel is repeated onto the full grid,
    # and voxels with no value take the value of the nearest bone voxel
    coarse = vol[::2, ::2, ::2]
    full = common.strain_on_grid(coarse, m.shape)
    assert full.shape == m.shape and np.array_equal(full[::2, ::2, ::2], coarse)
    assert np.array_equal(full[1::2, 1::2, 1::2], coarse[:full[1::2, 1::2, 1::2].shape[0],
                                                          :full[1::2, 1::2, 1::2].shape[1],
                                                          :full[1::2, 1::2, 1::2].shape[2]])
    assert common.strain_on_grid(vol[:, :3], m.shape) is None
    filled = common.fill_from_bone(vol)
    assert np.array_equal(filled[m > 0], vol[m > 0]) and (filled > 0).all()


def test_uniform_compression_gives_a_uniform_strain_volume():
    m = np.ones((6, 5, 4), dtype=np.uint8)
    fe = run_fe_analysis(m, VOX, E_bone=E, nu=NU, applied_strain=STRAIN, verbose=False)
    vol = common.strain_to_voxels(fe["strain_field"], m.shape, VOX, "eps_zz")
    assert np.allclose(vol, -STRAIN, atol=1e-9)


@pytest.mark.parametrize("solver", ["tet", "hex"])
def test_multigrid_solve_matches_direct(monkeypatch, solver):
    pytest.importorskip("pyamg")
    monkeypatch.setenv("TRABECULAR_FE_RTOL", "1e-10")      # exactness check
    m = _porous()
    fn = tet.run_techmesh_analysis if solver == "tet" else run_fe_analysis

    def run(mode, pre):
        monkeypatch.setenv("TRABECULAR_FE_SOLVER", mode)
        monkeypatch.setenv("TRABECULAR_FE_PRECONDITIONER", pre)
        fe = fn(m, VOX, load_type="compression", E_bone=E, nu=NU,
                applied_strain=STRAIN, verbose=False)
        return fe, dict(linear_solve.last_solve_info)

    direct, _ = run("direct", "auto")
    amg, info = run("pcg", "amg")
    assert info["method"] == "pcg-amg"
    assert info["iterations"] < 200
    assert amg["apparent_modulus"] == pytest.approx(direct["apparent_modulus"], rel=1e-7)


def test_rigid_body_modes_have_no_strain_energy():
    from skfem import ElementHex1, ElementVector
    mesh, _, _ = bone_to_hex_mesh(np.ones((3, 3, 3), dtype=np.uint8), VOX)
    dm = common.NodalDofs(mesh, ElementVector(ElementHex1()))
    K = common.assemble_elasticity(mesh, dm, NU, E)
    B = common.rigid_body_modes(mesh.p, np.arange(dm.N))
    energy = np.abs((K @ B)).max()
    assert energy < 1e-9 * abs(K).max() * np.abs(B).max()


def test_load_bearing_mask_keeps_only_bone_joining_the_loaded_faces():
    from trabecular.fe.common import load_bearing_mask
    m = np.zeros((10, 8, 8), np.uint8)
    m[:, 1:3, 1:3] = 1                      # column joining both faces
    m[2:5, 5:7, 5:7] = 1                    # floating block
    m[0:4, 5, 1] = 1                        # touches the bottom face only
    m[4, 3, 3] = 1                          # joined to the column by a corner only
    keep, removed = load_bearing_mask(m, axis=0)
    assert keep[:, 1:3, 1:3].all() and keep.sum() == 40
    assert removed == int(m.sum()) - 40
    # nothing spans: the largest 26-connected piece is kept, as before
    keep2, _ = load_bearing_mask(m[:5], axis=0)
    assert keep2.sum() > 0


def test_fe_reports_removed_voxels_and_ignores_floating_bone():
    m = np.zeros((8, 8, 8), np.uint8)
    m[:, 2:6, 2:6] = 1
    a = run_fe_analysis(m, VOX, verbose=False)
    m2 = m.copy()
    m2[3:5, 0, 0] = 1                       # a floating speck
    b = run_fe_analysis(m2, VOX, verbose=False)
    assert b["removed_voxels"] == 2 and a["removed_voxels"] == 0
    assert b["apparent_modulus"] == pytest.approx(a["apparent_modulus"], rel=1e-9)


@pytest.mark.parametrize("solver", ["hex", "tet"])
def test_default_tolerance_keeps_the_modulus(monkeypatch, solver):
    monkeypatch.delenv("TRABECULAR_FE_RTOL", raising=False)
    m = _porous()
    fn = tet.run_techmesh_analysis if solver == "tet" else run_fe_analysis
    monkeypatch.setenv("TRABECULAR_FE_SOLVER", "direct")
    direct = fn(m, VOX, E_bone=E, nu=NU, applied_strain=STRAIN, verbose=False)
    monkeypatch.setenv("TRABECULAR_FE_SOLVER", "pcg")
    pcg = fn(m, VOX, E_bone=E, nu=NU, applied_strain=STRAIN, verbose=False)
    assert pcg["apparent_modulus"] == pytest.approx(direct["apparent_modulus"], rel=1e-5)
