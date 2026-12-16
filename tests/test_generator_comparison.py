"""Tests for trabecular.generator_comparison and scripts/compare_generators.py."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trabecular import generator_comparison as gc  # noqa: E402

SHAPE = (40, 40, 40)


@pytest.mark.parametrize("method", [m for m in gc.METHODS if m != "ours"])
def test_comparators_hit_bvtv_and_are_reproducible(method):
    a = gc.generate(method, SHAPE, 0.35, gc.SCALE_RANGE[method][0] * 2, seed=3)
    b = gc.generate(method, SHAPE, 0.35, gc.SCALE_RANGE[method][0] * 2, seed=3)
    assert a.shape == SHAPE and a.dtype == bool
    assert abs(a.mean() - 0.35) < 0.02
    assert np.array_equal(a, b)


def test_ours_runs_through_the_project_generator():
    v = gc.generate("ours", (48, 48, 48), 0.33, 2.5, seed=1)
    assert v.shape == (48, 48, 48)
    assert abs(v.mean() - 0.33) < 0.05


def test_unknown_method_is_refused():
    with pytest.raises(ValueError):
        gc.generate("nope", SHAPE, 0.3, 5.0)


def test_thickness_grows_with_scale():
    thin = gc.mean_thickness_um(gc.generate("blobs", SHAPE, 0.35, 1.5, 1), 10.0)
    thick = gc.mean_thickness_um(gc.generate("blobs", SHAPE, 0.35, 4.0, 1), 10.0)
    assert thick > 1.5 * thin


def test_scale_for_inverts_the_table():
    cal = {"bvtv": np.array([0.3, 0.4]), "scales": np.array([1.0, 2.0, 4.0]),
           "tbth_um": np.array([[100.0, 200.0, 400.0], [120.0, 240.0, 480.0]])}
    assert gc.scale_for(cal, 0.3, 200.0) == pytest.approx(2.0)
    assert gc.scale_for(cal, 0.35, 220.0) == pytest.approx(2.0)
    assert gc.scale_for(cal, 0.3, 50.0) == 1.0          # clipped low
    assert gc.scale_for(cal, 0.3, 900.0) == 4.0         # clipped high


def test_fe_matches_analytic_cases():
    # a straight column carries load in proportion to its area
    m = np.zeros((20, 12, 12), bool)
    m[:, 4:8, 4:8] = True
    assert gc.apparent_modulus(m, axis=0) == pytest.approx(16 / 144, rel=0.05)
    # the same column lying along x carries nothing axially but all along x
    mx = np.zeros((12, 12, 20), bool)
    mx[4:8, 4:8, :] = True
    assert gc.apparent_modulus(mx, axis=0) == 0.0
    assert gc.apparent_modulus(mx, axis=2) == pytest.approx(16 / 144, rel=0.05)
    # a solid block between bonded platens is a little stiffer than E
    assert 1.0 < gc.apparent_modulus(np.ones((10, 10, 10), bool)) < 1.35


def test_mil_detects_anisotropy():
    rng = np.random.default_rng(0)
    from scipy import ndimage as ndi
    iso = ndi.gaussian_filter(rng.standard_normal((48, 48, 48)), 2.0) > 0
    rods = ndi.gaussian_filter(rng.standard_normal((48, 48, 48)), (8.0, 2.0, 2.0)) > 0
    da_iso, _, _ = gc.mil_fabric(iso, n_dirs=32)
    da_rod, axis, _ = gc.mil_fabric(rods, n_dirs=32)
    assert da_iso < 0.25
    assert da_rod > da_iso + 0.25
    assert abs(axis[0]) > 0.9            # longest intercepts along array axis 0


def test_correlation_length_reflects_elongation():
    rng = np.random.default_rng(1)
    from scipy import ndimage as ndi
    m = ndi.gaussian_filter(rng.standard_normal((48, 48, 48)), (6.0, 2.0, 2.0)) > 0
    xi_z, xi_xy = gc.correlation_function(m, 20)
    assert xi_z[0] == pytest.approx(1.0) and xi_xy[0] == pytest.approx(1.0)
    assert gc.correlation_length(xi_z, 1.0) > 2 * gc.correlation_length(xi_xy, 1.0)


def test_measure_returns_every_metric():
    m = gc.generate("blobs", (32, 32, 32), 0.35, 2.0, 2)
    out = gc.measure(m, 39.0, fe=True, fe_bin=1, r_max=10)
    for k in gc.CALIBRATED + gc.JUDGED:
        assert np.isfinite(out[k]), k
    assert out["BVTV"] == pytest.approx(m.mean())
    assert 0 < out["E_z_rel"] < out["BVTV"]


def test_compare_and_floor():
    rng = np.random.default_rng(2)
    def row(shift):
        r = {k: float(rng.normal(1.0 + shift, 0.1)) for k in gc.JUDGED + gc.CALIBRATED}
        r["xi_z"] = [1.0, 0.5, 0.1]
        r["xi_xy"] = [1.0, 0.4, 0.0]
        return r
    real = [row(0.0) for _ in range(20)]
    for i, r in enumerate(real):
        r["specimen"] = str(i % 4)
    good = [row(0.0) for _ in range(20)]
    bad = [row(1.0) for _ in range(20)]
    s = gc.compare(real, {"good": good, "bad": bad}, groups=np.array([r["specimen"] for r in real]))
    assert s["overall"]["good"]["mean_abs_smd"] < 1.0 < s["overall"]["bad"]["mean_abs_smd"]
    assert s["overall"]["bad"]["c2st_accuracy"] > 0.9
    assert s["overall"]["good"]["c2st_accuracy"] < 0.8
    nn = gc.nearest_other_specimen(real)
    assert all(real[j]["specimen"] != real[i]["specimen"] for i, j in enumerate(nn))


def test_screen_cube_rejects_solid_and_bright_regions():
    sys.path.insert(0, str(ROOT / "scripts"))
    import compare_generators as cg
    rng = np.random.default_rng(3)
    from scipy import ndimage as ndi
    field = ndi.gaussian_filter(rng.standard_normal((48, 48, 48)), 2.0)
    trab = (field / field.std() > 0.3).astype(np.float32)
    gray = 100 + 100 * trab + rng.normal(0, 5, trab.shape)
    _, ok = cg.screen_cube(gray)
    assert ok["ok"]
    solid = gray.copy()
    solid[:, :24] = 200 + rng.normal(0, 5, solid[:, :24].shape)
    assert not cg.screen_cube(solid)[1]["ok"]
    cement = gray.copy()
    cement[:12, :12, :12] = 500
    assert not cg.screen_cube(cement)[1]["ok"]


def test_script_end_to_end(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import compare_generators as cg
    rng = np.random.default_rng(4)
    from scipy import ndimage as ndi
    scans = []
    for s in range(3):
        field = ndi.gaussian_filter(rng.standard_normal((64, 32, 32)), (3.0, 1.5, 1.5))
        trab = field / field.std() > 0.25
        gray = (100 + 100 * trab + rng.normal(0, 5, trab.shape)).astype(np.float32)
        p = tmp_path / f"Specimen{s + 1}_VOI1.npy"
        np.save(p, gray)
        scans.append(str(p))
    out = tmp_path / "out"
    cg.main(["--out", str(out), "cubes", "--scans", *scans, "--voxel-um", "39", "--cube", "32"])
    meta = json.load(open(out / "real_cubes.json"))
    assert len(meta["cubes"]) == 6
    cg.main(["--out", str(out), "calibrate", "--methods", "blobs", "gyroid",
             "--bvtv-grid", "0.3", "0.45"])
    cg.main(["--out", str(out), "run", "--methods", "blobs", "gyroid", "--no-fe"])
    cg.main(["--out", str(out), "report"])
    s = json.load(open(out / "summary.json"))
    assert set(s["overall"]) == {"blobs", "gyroid", "real_other"}
    for f in ("metrics.csv", "fig_metrics.png", "fig_smd.png", "fig_correlation.png", "fig_examples.png",
              "fig_overview.png", "real_cubes_packed.npz"):
        assert (out / f).exists(), f


def test_packed_cubes_round_trip(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import compare_generators as cg
    stack = np.random.default_rng(5).random((3, 9, 9, 9)) > 0.6
    cg.save_packed_cubes(tmp_path, stack)
    assert np.array_equal(cg.load_real_cubes(tmp_path).astype(bool), stack)


def test_mil_anisotropy_matches_bonej_definition():
    # parallel plates normal to x: fully anisotropic, DA close to 1
    plates = np.zeros((48, 48, 48), bool)
    for x0 in range(4, 44, 12):
        plates[:, :, x0:x0 + 4] = True
    da_p, _, _ = gc.mil_anisotropy(plates, n_dirs=120, n_lines=1500)
    assert da_p > 0.95
    # isotropic random structure: DA small
    from scipy import ndimage as ndi
    rng = np.random.default_rng(0)
    iso = ndi.gaussian_filter(rng.standard_normal((48, 48, 48)), 2.0) > 0
    da_i, _, _ = gc.mil_anisotropy(iso, n_dirs=120, n_lines=1500)
    assert da_i < 0.2
    # elongated along z: longest MIL along array axis 0
    rods = ndi.gaussian_filter(rng.standard_normal((48, 48, 48)), (8.0, 2.0, 2.0)) > 0
    da_r, axis, _ = gc.mil_anisotropy(rods, n_dirs=120, n_lines=1500)
    assert da_r > da_i + 0.3 and abs(axis[0]) > 0.9
    # BoneJ's DA = 1 - (rmin/rmax)^2 is never below the older 1 - rmin/rmax
    da_old, _, _ = gc.mil_fabric(rods, n_dirs=32)
    assert da_r >= da_old - 0.05
    # reproducible
    assert gc.mil_anisotropy(rods, n_dirs=60, n_lines=500)[0] == \
        gc.mil_anisotropy(rods, n_dirs=60, n_lines=500)[0]


def test_measure_reports_both_da_definitions():
    m = gc.generate("blobs", (32, 32, 32), 0.35, 2.0, 2)
    out = gc.measure(m, 39.0, fe=False, r_max=10)
    assert 0.0 <= out["DA_fabric"] <= out["DA"] + 0.05 <= 1.05
