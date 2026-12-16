"""Tests for the quantum bridge (trabecular.bridge), datasets and their page."""
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from trabecular import bridge as B
from trabecular import datasets as D

ROOT = Path(__file__).resolve().parent.parent


def test_pca_components_reapply_and_explain_variance():
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(40, 2))
    X = latent @ rng.normal(size=(2, 6)) + 0.01 * rng.normal(size=(40, 6))
    Z, info = B.reduce(X, "pca", 3)
    assert Z.shape == (40, 3)
    assert sum(info["explained_variance_ratio"][:2]) > 0.99
    assert np.allclose(B.apply_pca(X, info), Z)
    assert np.allclose(B.apply_pca(X[:1], info), Z[:1])


def test_encodings():
    Z = np.array([[0.0, 1.0, -2.0], [1.0, 3.0, 2.0], [0.5, 2.0, 0.0]])
    E, info = B.encode(Z, "angle")
    assert info["qubits"] == 3
    assert E.min() == pytest.approx(0) and E.max() == pytest.approx(np.pi)
    A, ainfo = B.encode(Z, "amplitude")
    assert ainfo["qubits"] == 2 and A.shape == (3, 4)
    assert np.allclose(np.linalg.norm(A, axis=1), 1.0)
    assert B.qubit_estimate(5, "amplitude") == 3 and B.qubit_estimate(5, "angle") == 5


def test_cut_cubes_and_image_features():
    v = np.zeros((40, 40, 40), np.uint8)
    v[:20] = 1
    cubes = B.cut_cubes(v, 20, min_fraction=0.5)
    assert len(cubes) == 4 and all(o[0] == 0 for o, _ in cubes)
    f = B.image_features(np.ones((30, 20, 10)), size=6)
    assert f.shape == (216,) and np.allclose(f, 1)


@pytest.fixture(scope="module")
def small_dataset():
    spec = D.DatasetSpec(groups=[D.Group("low", 3, (0.18, 0.22), (120, 140)),
                                 D.Group("high", 3, (0.38, 0.42), (170, 190), aniso=(2, 2),
                                         perforation=0.3)],
                         shape_zyx=(32, 32, 32), seed=4)
    return spec, D.generate_dataset(spec)


def test_dataset_parameters_are_reproducible(small_dataset):
    spec, samples = small_dataset
    assert D.sample_parameters(spec) == D.sample_parameters(spec)
    assert [s["group"] for s in samples] == ["low"] * 3 + ["high"] * 3
    assert len({s["seed"] for s in samples}) == 6
    for s in samples:
        assert abs(s["bvtv"] - s["bvtv_target"]) < 0.03
        assert "ConnD_per_mm3" in s["morphometrics"]
    even = D.sample_parameters(D.DatasetSpec(groups=[D.Group("g", 3, (0.2, 0.4), (100, 100),
                                                             sampling="even")]))
    assert sorted(round(p["bvtv_target"], 6) for p in even) == [0.2, 0.3, 0.4]


def test_dataset_bundle_has_one_file_per_sample(small_dataset):
    spec, samples = small_dataset
    zf = zipfile.ZipFile(io.BytesIO(D.dataset_bundle(samples, spec, "npy")))
    names = zf.namelist()
    assert sum(n.startswith("low/") for n in names) == 3
    assert "high/high_002_mask.npy" in names
    m = np.load(io.BytesIO(zf.read("low/low_000_mask.npy")))
    assert m.shape == (32, 32, 32) and set(np.unique(m)) <= {0, 1}
    csv_text = zf.read("dataset.csv").decode()
    assert csv_text.count("\n") == 7 and "m_ConnD_per_mm3" in csv_text
    assert json.loads(zf.read("manifest.json"))["spec"]["groups"][1]["perforation"] == 0.3


def test_bridge_bundle_and_export_items(small_dataset):
    spec, samples = small_dataset
    from trabecular.export import available_items, build_bundle
    X = np.array([[s["morphometrics"][k] for k in B.MORPH_FEATURES] for s in samples])
    Z, info = B.reduce(X, "pca", 2)
    state = {"bridge_samples": samples, "bridge_kind": "synthetic", "bridge_spec": spec.to_dict(),
             "bridge_reduced": {"Z": Z, "info": info, "X": X, "names": list(B.MORPH_FEATURES)}}
    items = {i.key: i for i in available_items(state)}
    assert {"datasets", "quantum_ready"} <= set(items)
    zf = zipfile.ZipFile(io.BytesIO(build_bundle([items["datasets"], items["quantum_ready"]], "npy")))
    names = zf.namelist()
    assert "datasets/low/low_000_mask.npy" in names
    assert "quantum_ready/encoded.npy" in names and "quantum_ready/loader_qiskit.py" in names
    man = json.loads(zf.read("quantum_ready/manifest.json"))
    assert man["encoding"]["qubits"] == 2 and len(man["reduction"]["components"]) == 2
    E = np.load(io.BytesIO(zf.read("quantum_ready/encoded.npy")))
    assert E.shape == (6, 2) and E.max() <= np.pi + 1e-9


def test_perforation_and_smoothing_options():
    from trabecular.fe.coupling import generate_bone_volume
    kw = dict(nx=48, ny=48, nz=48, target_bvtv=0.35, base_sigma=2.0, seed=11, close_iters=1,
              verbose=False, measure=False)
    a = generate_bone_volume(**kw)["bone_mask"]
    b = generate_bone_volume(perforation=0.0, **kw)["bone_mask"]
    assert np.array_equal(a, b)
    c = generate_bone_volume(perforation=0.3, **kw)["bone_mask"]
    assert abs(c.mean() - 0.35) < 0.02 and not np.array_equal(a, c)
    s = generate_bone_volume(smoothing=1.0, **kw)["bone_mask"]
    assert abs(s.mean() - 0.35) < 0.02


def test_make_dataset_script_writes_and_resumes(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("md", ROOT / "scripts" / "make_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = ["--out", str(tmp_path), "--shape", "24", "--format", "npy", "--no-measure",
            "--group", "a:2:0.3-0.35:120-140", "--group", "b:1:0.4-0.4:150-150:2-2:0.2"]
    mod.main(args)
    assert (tmp_path / "a" / "a_001_mask.npy").exists() and (tmp_path / "b" / "b_000_mask.npy").exists()
    rows = (tmp_path / "dataset.csv").read_text().strip().splitlines()
    assert len(rows) == 4
    mtime = (tmp_path / "a" / "a_000_mask.npy").stat().st_mtime
    mod.main(args)                                # resumes: nothing regenerated
    assert (tmp_path / "a" / "a_000_mask.npy").stat().st_mtime == mtime


def test_bridge_page_builds_reduces_and_exports(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("TRABECULAR_TRACKING", "off")
    at = AppTest.from_file(str(ROOT / "pages" / "5b_bridge.py"), default_timeout=300)
    at.run()
    assert not at.exception
    at.select_slider(key="br_side").set_value(32)
    at.number_input(key="br_g0_n").set_value(3)
    at.number_input(key="br_g1_n").set_value(3)
    at.run()
    at.button(key="br_generate").click().run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    assert len(at.session_state["bridge_samples"]) == 6
    at.button(key="br_reduce").click().run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    red = at.session_state["bridge_reduced"]
    assert red["Z"].shape[0] == 6
    at.button(key="br_prep_q").click().run()
    assert not at.exception
    assert at.session_state["_bridge_q_zip"][:2] == b"PK"


def test_inverse_pca_and_reconstruction_curve():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(30, 3)) @ rng.normal(size=(3, 12)) + 5.0
    Z, info = B.reduce(X, "pca", 3)
    assert np.allclose(B.inverse_pca(Z, info), X, atol=1e-8)        # rank 3: exact
    Z2, info2 = B.reduce(X, "pca", 1)
    assert not np.allclose(B.inverse_pca(Z2, info2), X)
    curve = B.reconstruction_curve(X, ks=(1, 2, 3))
    assert curve[1] > curve[2] > curve[3] and curve[3] < 1e-8
    assert B.nearest_sample(Z, Z[7] + 1e-6) == 7


def test_umap_model_is_saved_reused_and_inverted():
    pytest.importorskip("umap")
    pytest.importorskip("joblib")
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (30, 6)), rng.normal(4, 1, (30, 6))])
    y = np.r_[np.zeros(30), np.ones(30)]
    Z, info = B.reduce(X, "umap", 2, seed=0)
    assert "_model" in info and "_model" not in B.public_info(info)
    # new samples from each group land among their own group
    new = np.vstack([rng.normal(0, 1, (5, 6)), rng.normal(4, 1, (5, 6))])
    Zn = B.apply_umap(new, info)
    c0, c1 = Z[y == 0].mean(axis=0), Z[y == 1].mean(axis=0)
    closer = np.linalg.norm(Zn - c0, axis=1) < np.linalg.norm(Zn - c1, axis=1)
    assert closer[:5].all() and not closer[5:].any()
    # the nearest stored sample always leads back to the right group
    near = np.array([B.nearest_sample(Z, z) for z in Zn])
    assert (near[:5] < 30).all() and (near[5:] >= 30).all()
    # inside the region covered by the training samples the inverse does too
    Zin = np.array([Z[np.argsort(np.linalg.norm(Z - z, axis=1))[:6]].mean(axis=0) for z in Zn])
    Xb = B.inverse_umap(Zin, info)
    assert Xb.shape == new.shape and np.isfinite(Xb).all()
    assert Xb[:5].mean() < 2 < Xb[5:].mean()
    # outside it the inverse is unreliable, and says so
    with pytest.warns(RuntimeWarning, match="nearest_sample"):
        B.inverse_umap(Z.max(axis=0, keepdims=True) + 10.0, info)
    # the export carries the model, and a reloaded model gives the same placement
    E, enc = B.encode(Z, "angle")
    zb = B.bridge_bundle([f"s{i}" for i in range(len(X))], y.astype(int), X, [f"f{j}" for j in range(6)],
                         Z, info, E, enc)
    with zipfile.ZipFile(io.BytesIO(zb)) as zf:
        names = zf.namelist()
        manifest = json.loads(zf.read("manifest.json"))
        model = B.load_umap_model(zf.read("umap_model.joblib"))
    assert "umap_model.joblib" in names and "_model" not in manifest["reduction"]
    np.testing.assert_allclose(B.apply_umap(new, manifest["reduction"], model), Zn, atol=1e-5)


def test_pca_bundle_has_no_model_file():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20, 5))
    Z, info = B.reduce(X, "pca", 2)
    E, enc = B.encode(Z, "angle")
    zb = B.bridge_bundle([f"s{i}" for i in range(20)], [0] * 20, X, [f"f{j}" for j in range(5)], Z, info, E, enc)
    with zipfile.ZipFile(io.BytesIO(zb)) as zf:
        assert "umap_model.joblib" not in zf.namelist()
