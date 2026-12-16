"""Tests for trabecular.export (results bundle) and the sidebar export panel."""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "fe_coupling"))

from trabecular import export  # noqa: E402


@pytest.fixture(scope="module")
def session():
    from step3_generator_fe_coupling import generate_bone_volume, generate_grayscale, run_fe_analysis
    vol = generate_bone_volume(nx=16, ny=16, nz=12, target_bvtv=0.35, seed=3, close_iters=1,
                               voxel_um=39.0, verbose=False)
    mask = vol["bone_mask"]
    fe = run_fe_analysis(mask, 0.039, verbose=False)
    return {
        "bone_volume": vol,
        "pipeline_gray": generate_grayscale(mask, seed=3),
        "pipeline_voxel_mm": 0.039,
        "real_volume": (np.random.default_rng(0).random((10, 12, 14)) * 255).astype(np.uint8),
        "real_bone_mask": (np.random.default_rng(1).random((10, 12, 14)) > 0.6).astype(np.uint8),
        "real_voxel_um": 50.0,
        "real_morphometrics": {"BVTV": 0.4, "TbTh_um_mean": 210.0, "thickness_map": np.zeros(3)},
        "fe_results": fe, "fe_bone_mask": mask, "fe_voxel_mm": 0.039,
        "gen_architecture": {"DA": 0.5, "ConnD_per_mm3": 3.4},
    }


def test_available_items_finds_everything(session):
    keys = [i.key for i in export.available_items(session)]
    assert keys == ["generated_mask", "generated_morphometrics", "synthetic_greyscale",
                    "real_scan", "real_mask", "real_morphometrics", "fe_results"]
    assert export.available_items({}) == []


def test_scalars_drop_arrays(session):
    items = {i.key: i for i in export.available_items(session)}
    assert "thickness_map" not in items["real_morphometrics"].data["morphometrics"]
    assert items["generated_morphometrics"].data["architecture"]["DA"] == 0.5


@pytest.mark.parametrize("fmt", ["npy", "tiff", "nifti"])
def test_volume_round_trip(fmt):
    vol = np.random.default_rng(2).random((5, 6, 7)).astype(np.float32)
    if fmt == "nifti":
        nib = pytest.importorskip("nibabel")
    ext, data = export.volume_bytes(vol, 39.0, fmt)
    if fmt == "npy":
        back = np.load(io.BytesIO(data))
    elif fmt == "tiff":
        import tifffile
        with tifffile.TiffFile(io.BytesIO(data)) as tf:
            back = tf.asarray()
            assert tf.imagej_metadata["spacing"] == pytest.approx(39.0)
    else:
        import gzip
        img = nib.Nifti1Image.from_bytes(gzip.decompress(data))
        back = np.asarray(img.dataobj).transpose(2, 1, 0)
        assert img.header.get_zooms() == pytest.approx((0.039, 0.039, 0.039))
    assert ext in (".npy", ".tif", ".nii.gz")
    assert np.allclose(back, vol)


def test_bundle_contents(session):
    items = export.available_items(session)
    data = export.build_bundle(items, "npy", app_version="9.9")
    zf = zipfile.ZipFile(io.BytesIO(data))
    names = set(zf.namelist())
    assert {"README.txt", "manifest.json", "generated_mask.npy", "synthetic_greyscale.npy",
            "real_scan.npy", "real_mask.npy", "real_morphometrics.csv",
            "generated_morphometrics.json", "fe_results/fe_summary.json",
            "fe_results/fe_elements.csv", "fe_results/fe_strain_von_mises.npy",
            "fe_results/fe_mask.npy"} <= names
    assert sum(n.startswith("fe_results/fe_strain_") for n in names) == 8
    manifest = json.loads(zf.read("manifest.json"))
    assert manifest["app_version"] == "9.9"
    assert {f["file"] for f in manifest["files"]} | {"manifest.json", "README.txt"} == names
    mask = np.load(io.BytesIO(zf.read("generated_mask.npy")))
    assert np.array_equal(mask, session["bone_volume"]["bone_mask"])
    summary = json.loads(zf.read("fe_results/fe_summary.json"))
    assert summary["apparent_modulus"] == pytest.approx(session["fe_results"]["apparent_modulus"])
    header = zf.read("fe_results/fe_elements.csv").decode().splitlines()[0]
    assert header.startswith("x_mm,y_mm,z_mm,eps_von_mises")
    vm = np.load(io.BytesIO(zf.read("fe_results/fe_strain_von_mises.npy")))
    assert vm.shape == session["fe_bone_mask"].shape and vm.max() > 0
    assert "generated_mask.npy (39.00 um voxels)" in zf.read("README.txt").decode()


def test_unknown_format_is_refused(session):
    with pytest.raises(ValueError):
        export.build_bundle(export.available_items(session), "bmp")


def test_export_panel_prepares_a_download(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("TRABECULAR_TRACKING", "off")
    monkeypatch.setenv("TRABECULAR_EDITION", "v1")
    at = AppTest.from_file(str(ROOT / "pages" / "1_generator.py"), default_timeout=180)
    at.run()
    at.sidebar.selectbox[0].set_value(32)
    at.sidebar.selectbox[1].set_value(16)
    at.run()
    [b for b in at.sidebar.button if "Generate" in b.label][0].click().run()
    assert not at.exception
    at.run()          # run on its own (no router), the panel sees results on the next run
    [b for b in at.sidebar.button if b.label == "Prepare download"][0].click().run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    zf = zipfile.ZipFile(io.BytesIO(at.session_state["_export_zip"][1]))
    assert any(n.startswith("generated_mask.") for n in zf.namelist())


def test_export_panel_under_the_router_is_filled_after_the_page(monkeypatch, session):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("TRABECULAR_TRACKING", "off")
    monkeypatch.setenv("TRABECULAR_EDITION", "v1")
    monkeypatch.delenv("TRABECULAR_PASSWORD", raising=False)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.session_state["bone_volume"] = session["bone_volume"]
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    assert "Export results" in [e.label for e in at.sidebar.expander]
    assert any(b.label == "Prepare download" for b in at.sidebar.button)
    assert "_router_active" not in at.session_state
    assert "_shared_sidebar_pending" not in at.session_state
