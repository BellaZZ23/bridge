"""Tests for trabecular.benchmark: reading scans, running the DVC, comparing codes."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from trabecular.benchmark import (
    benchmark, compare_distributions, describe, load_points, parse_crop,
    read_volume, run_dvc, strain_from_grid, truth_at, write_report,
)
from trabecular.dvc import uniform_strain_field, warp_volume

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def textured():
    from trabecular.fe.coupling import generate_bone_volume, generate_grayscale
    vol = generate_bone_volume(nx=48, ny=48, nz=48, target_bvtv=0.33, seed=42,
                               close_iters=1, measure=False, verbose=False)
    return generate_grayscale(vol["bone_mask"], seed=0).astype(np.float32)


def test_read_volume_formats(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    vol = (np.arange(4 * 5 * 6) % 251).astype(np.uint16).reshape(4, 5, 6)
    np.save(tmp_path / "v.npy", vol)
    assert np.array_equal(read_volume(tmp_path / "v.npy"), vol)
    tifffile.imwrite(tmp_path / "v.tif", vol)
    assert np.array_equal(read_volume(tmp_path / "v.tif"), vol)
    d = tmp_path / "slices"; d.mkdir()
    for k in range(4):
        tifffile.imwrite(d / f"img_{k}.tif", vol[k])         # img_10 would sort after img_9
    assert np.array_equal(read_volume(d), vol)
    vol.astype(">u2").tofile(tmp_path / "v.raw")
    raw = read_volume(tmp_path / "v.raw", shape=(4, 5, 6), dtype="uint16", byteorder=">")
    assert np.array_equal(raw, vol)
    from scipy.io import savemat
    savemat(tmp_path / "v.mat", {"img": np.transpose(vol, (1, 2, 0))})   # MATLAB (Y, X, Z)
    assert np.array_equal(read_volume(tmp_path / "v.mat"), vol)
    with pytest.raises(ValueError):
        read_volume(tmp_path / "v.raw")                       # no shape given


def test_parse_crop():
    assert parse_crop("2:10,,5:") == (slice(2, 10), slice(None), slice(5, None))
    assert parse_crop(None) == (slice(None),) * 3
    with pytest.raises(ValueError):
        parse_crop("1:2,3:4")


def test_rigid_translation_is_recovered(textured):
    u = np.zeros((3, *textured.shape)); u[0] = 1.5; u[2] = -2.0
    res = run_dvc(textured, warp_volume(textured, u), block=24, step=12)
    rep = benchmark(res, translation=(1.5, 0.0, -2.0))
    assert rep["ours"]["blocks"]["matched"] > 0
    assert rep["truth"]["rmse_vox"] < 0.15
    for c in ("ezz", "eyy", "exx"):                          # no strain in a rigid shift
        assert abs(rep["ours"]["strain"][c]["median"]) < 0.01


def test_uniform_strain_is_measured(textured):
    u = uniform_strain_field(textured.shape, axis=0, strain=-0.03)
    res = run_dvc(textured, warp_volume(textured, u), block=24, step=12)
    rep = benchmark(res, strain={0: -0.03})
    assert rep["ours"]["strain"]["ezz"]["median"] == pytest.approx(-0.03, abs=0.01)
    assert rep["truth"]["rmse_vox"] < 0.3


def test_strain_from_grid_is_exact_for_a_linear_field():
    z, y, x = np.meshgrid(np.arange(5.0), np.arange(6.0), np.arange(7.0), indexing="ij")
    step = 4.0
    u = np.stack([0.01 * z * step, 0.02 * x * step, -0.005 * y * step])   # grid units -> voxels
    e = strain_from_grid(u, step)
    assert np.allclose(e["ezz"], 0.01) and np.allclose(e["exx"], 0.0)
    assert np.allclose(e["exy"], 0.5 * (-0.005 + 0.02))


def test_compare_distributions():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    same = compare_distributions(a, rng.normal(0, 1, 5000))
    shifted = compare_distributions(a, rng.normal(0.5, 1, 5000))
    assert same["wasserstein"] < 0.1 and same["ks"] < 0.05
    assert shifted["wasserstein"] == pytest.approx(0.5, abs=0.1)
    assert shifted["mean_diff"] == pytest.approx(-0.5, abs=0.1)
    assert describe([np.nan, 1, 2, 3])["n"] == 3


def test_other_code_comparison_and_report(textured, tmp_path):
    u = np.zeros((3, *textured.shape)); u[1] = 1.0
    res = run_dvc(textured, warp_volume(textured, u), block=24, step=12)
    # a made-up "other code" on its own grid, in micrometres, with a little noise
    rng = np.random.default_rng(1)
    pts = rng.uniform(14, 34, size=(200, 3))
    vox = 20.0
    lines = ["X,Y,Z,U,V,W"]                                   # alternative column names
    for zz, yy, xx in pts:
        lines.append(f"{xx*vox},{yy*vox},{zz*vox},{rng.normal(0,0.02)*vox},{(1+rng.normal(0,0.02))*vox},{rng.normal(0,0.02)*vox}")
    (tmp_path / "other.csv").write_text("\n".join(lines))
    other = load_points(tmp_path / "other.csv", scale=vox)
    assert other["uy"].mean() == pytest.approx(1.0, abs=0.02)
    rep = benchmark(res, {"Other": other}, voxel_um=vox, translation=(0, 1, 0))
    e = rep["others"]["Other"]
    assert e["pointwise"]["rms_diff_vox"] < 0.2
    assert e["displacement"]["uy"]["compare"]["wasserstein"] < 0.15
    files = write_report(rep, res, tmp_path / "out", {"Other": other})
    names = {p.name for p in files}
    assert {"summary.json", "summary.csv", "ours_points.csv"} <= names
    assert json.loads((tmp_path / "out" / "summary.json").read_text())["truth"]["rmse_vox"] < 0.15


def test_load_points_reports_missing_columns(tmp_path):
    (tmp_path / "bad.csv").write_text("x,y,z,ux\n1,2,3,4\n")
    with pytest.raises(ValueError, match="uy"):
        load_points(tmp_path / "bad.csv")


def test_command_line(textured, tmp_path):
    np.save(tmp_path / "ref.npy", textured)
    u = np.zeros((3, *textured.shape)); u[0] = 1.0
    np.save(tmp_path / "def.npy", warp_volume(textured, u).astype(np.float32))
    sys.path.insert(0, str(ROOT / "scripts"))
    import dvc_benchmark
    dvc_benchmark.main(["--ref", str(tmp_path / "ref.npy"), "--def", str(tmp_path / "def.npy"),
                        "--translation", "1", "0", "0", "--out", str(tmp_path / "res")])
    rep = json.loads((tmp_path / "res" / "summary.json").read_text())
    assert rep["truth"]["rmse_vox"] < 0.15
