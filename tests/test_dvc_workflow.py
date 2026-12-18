"""Tests for the DVC step of the app (trabecular.dvc_workflow) and its export."""
import io
import json
import zipfile

import numpy as np
import pytest

from trabecular import dvc_workflow as W


@pytest.fixture(scope="module")
def speckle():
    """Smooth random texture, enough for block matching."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(1)
    v = gaussian_filter(rng.standard_normal((40, 56, 56)), 1.2)
    return ((v - v.min()) / np.ptp(v) * 200).astype(np.float32)


def test_translation_is_recovered(speckle):
    u = W.imposed_field("translation", speckle.shape, translation=(0.3, -1.2, 2.4))
    res = W.analyse(speckle, W.deform(speckle, u), block=16, step=8, voxel_um=10.0, u_true=u)
    s = res["summary"]
    assert s["blocks_matched"] == s["blocks_total"] > 0
    assert s["rmse_vox"] < 0.05
    assert s["rmse_um"] == pytest.approx(s["rmse_vox"] * 10.0)
    assert np.allclose(s["bias_vox"], 0, atol=0.05)
    assert res["dense_u"].shape == (3, *speckle.shape)
    assert abs(res["dense_u"][2].mean() - 2.4) < 0.05


def test_uniform_strain_is_measured(speckle):
    u = W.imposed_field("uniform_strain", speckle.shape, axis=2, strain=-0.02)
    # centred: no displacement in the middle
    assert abs(u[2][:, :, 27:29].mean()) < 0.02
    res = W.analyse(speckle, W.deform(speckle, u), block=16, step=8, u_true=u)
    assert res["summary"]["mean_exx"] == pytest.approx(-0.02, abs=0.002)
    assert abs(res["summary"]["mean_ezz"]) < 0.002
    # a micro-FE field on a large bone is solved on a binned copy and interpolated
    # back; a solid block under 1% compression keeps a uniform 1% strain
    u, fe = W.fe_field(np.ones((32, 32, 32), np.uint8), 39.0, applied_strain=0.01,
                       amplify=1.0, max_bone_voxels=5000)
    assert fe["binning"] == 2 and u.shape == (3, 32, 32, 32)
    slope = np.polyfit(np.arange(4, 28), u[0].mean(axis=(1, 2))[4:28], 1)[0]
    assert slope == pytest.approx(-0.01, rel=0.05)


def test_pair_checks():
    with pytest.raises(ValueError, match="different sizes"):
        W.check_pair(np.zeros((30, 30, 30)), np.zeros((30, 30, 31)), 16)
    with pytest.raises(ValueError, match="too small"):
        W.check_pair(np.zeros((10, 30, 30)), np.zeros((10, 30, 30)), 16)
    assert W.n_blocks((40, 56, 56), 16, 8) == 3 * 5 * 5          # centres 8..24 and 8..40


def test_points_table_has_one_row_per_block(speckle):
    u = W.imposed_field("translation", speckle.shape, translation=(0, 0, 1.0))
    res = W.analyse(speckle, W.deform(speckle, u), block=16, step=8, voxel_um=5.0, u_true=u)
    header, rows = W.points_table(res, 5.0)
    assert rows.shape == (res["summary"]["blocks_total"], len(header))
    assert {"ux_um", "ezz", "ux_true_vox"} <= set(header)
    col = header.index("ux_um")
    assert np.nanmean(rows[:, col]) == pytest.approx(5.0, abs=0.2)


def test_dvc_export_bundle(speckle):
    from trabecular.export import available_items, build_bundle
    u = W.imposed_field("translation", speckle.shape, translation=(0, 1.0, 0))
    d = W.deform(speckle, u)
    res = W.analyse(speckle, d, block=16, step=8, voxel_um=10.0, u_true=u)
    res.update({"mode": "Known deformation test", "source": "test", "voxel_um": 10.0,
                "field": "Rigid translation", "field_params": {"translation": [0, 1, 0]},
                "u_true": u.astype(np.float32), "reference": speckle, "deformed": d})
    items = [i for i in available_items({"dvc_result": res}) if i.key == "dvc_results"]
    assert items
    zf = zipfile.ZipFile(io.BytesIO(build_bundle(items, "npy")))
    names = set(zf.namelist())
    for n in ("dvc_summary.json", "dvc_blocks.csv", "dvc_ux_voxels.npy",
              "imposed_ux_voxels.npy", "reference.npy", "deformed.npy"):
        assert f"dvc_results/{n}" in names
    summary = json.loads(zf.read("dvc_results/dvc_summary.json"))
    assert summary["rmse_vox"] < 0.05 and summary["imposed_field"] == "Rigid translation"
    uy = np.load(io.BytesIO(zf.read("dvc_results/dvc_uy_voxels.npy")))
    assert uy.shape == speckle.shape and abs(uy.mean() - 1.0) < 0.05


def test_read_any_picks_the_reader(tmp_path):
    from trabecular.volume_io import read_any

    class Up(io.BytesIO):
        def __init__(self, data, name):
            super().__init__(data)
            self.name = name

    vol = np.arange(4 * 5 * 6, dtype=np.uint16).reshape(4, 5, 6)
    buf = io.BytesIO()
    np.save(buf, vol)
    out, vox = read_any([Up(buf.getvalue(), "scan.npy")])
    assert np.array_equal(out, vol) and vox is None

    tifffile = pytest.importorskip("tifffile")
    stack = np.arange(4 * 32 * 32, dtype=np.uint16).reshape(4, 32, 32)
    tb = io.BytesIO()
    tifffile.imwrite(tb, stack, photometric="minisblack")
    zb = io.BytesIO()
    with zipfile.ZipFile(zb, "w") as zf:
        zf.writestr("stack.tif", tb.getvalue())
    out, _ = read_any(Up(zb.getvalue(), "scan.zip"))
    assert np.array_equal(out, stack)


def test_known_deformation_script_runs(tmp_path):
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("dkd", root / "scripts" / "dvc_known_deformation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from scipy.ndimage import gaussian_filter
    v = gaussian_filter(np.random.default_rng(2).standard_normal((64, 64, 64)), 1.2)
    np.save(tmp_path / "scan.npy", v.astype(np.float32))
    mod.main(["--scan", str(tmp_path / "scan.npy"), "--voxel-um", "10", "--cylinder", "30",
              "--quick", "--only", "translation,strain", "--out", str(tmp_path / "out")])
    res = json.loads((tmp_path / "out" / "results.json").read_text())
    by = {c["case"]: c for c in res["cases"]}
    assert by["shift (0.4, 1.3, -2.2)"]["rmse_vox"] < 0.1
    comp = by["compression Z 1.0%"]
    assert comp["measured_ezz"] == pytest.approx(-0.01, abs=0.002)
    assert (tmp_path / "out" / "fig_dvc_validation.png").exists()
    # the annulus mask keeps blocks inside the cylinder only
    m = mod.material_mask((4, 21, 21), cylinder=[10, 3], z="1:3")
    assert m[2, 10, 10] == False and m[2, 10, 15] and not m[0].any()  # noqa: E712


def test_reference_displacement_and_contrast_equalisation(speckle):
    # backward warping: a uniform strain e reads as e / (1 - e) on the reference
    u = W.imposed_field("uniform_strain", speckle.shape, axis=2, strain=0.02)
    pts = np.array([[20.0, 28.0, 50.0]])
    U = W.reference_displacement(u, pts)
    assert U[0, 2] == pytest.approx(0.02 / 0.98 * (50.0 - (speckle.shape[2] - 1) / 2), abs=1e-3)
    # a contrast ramp across X is removed
    ramp = speckle * np.linspace(0.5, 2.0, speckle.shape[2])[None, None, :]
    eq = W.equalise_contrast(ramp)
    left, right = eq[:, :, 8:20].std(), eq[:, :, -20:-8].std()
    assert 0.8 < left / right < 1.25
    res = W.analyse(speckle, W.deform(speckle, u), block=16, step=8, equalise=True)
    assert res["summary"]["contrast_equalised"]
    assert res["summary"]["mean_exx"] == pytest.approx(0.02 / 0.98, abs=0.002)
