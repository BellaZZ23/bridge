"""Tests for the large-volume viewer service: chunked upload, pyramid, serving."""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("zarr")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient            # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("VIEWER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("VIEWER_TOKEN", raising=False)
    monkeypatch.delenv("VIEWER_PUBLIC_URL", raising=False)
    import viewer_service.app as service
    service = importlib.reload(service)
    return TestClient(service.app), service


def _upload(c, payload: bytes, filename: str, chunk: int, voxel_um=39.0, headers=None):
    h = headers or {}
    r = c.post("/api/uploads", headers=h)
    assert r.status_code == 200, r.text
    uid = r.json()["upload_id"]
    for n, start in enumerate(range(0, len(payload), chunk)):
        r = c.put(f"/api/uploads/{uid}/{n}", content=payload[start:start + chunk], headers=h)
        assert r.status_code == 200, r.text
    return c.post(f"/api/uploads/{uid}/complete",
                  json={"filename": filename, "voxel_um": voxel_um}, headers=h)


def _npy_bytes(arr, tmp_path):
    p = tmp_path / "vol.npy"
    np.save(p, arr)
    return p.read_bytes()


def test_chunked_upload_builds_a_pyramid(client, tmp_path):
    c, service = client
    rng = np.random.default_rng(0)
    vol = rng.integers(0, 4000, size=(70, 150, 130)).astype(np.uint16)
    r = _upload(c, _npy_bytes(vol, tmp_path), "scan.npy", chunk=200_000)
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["shape_zyx"] == [70, 150, 130]
    assert out["levels"][1] == [35, 75, 65]
    assert out["levels"][-1][0] >= 4 and max(out["levels"][-1]) <= 150
    assert out["neuroglancer_url"].startswith("https://neuroglancer-demo.appspot.com/#!")

    import zarr
    store = Path(service.VOLUMES) / f"{out['volume_id']}.zarr"
    root = zarr.open_group(str(store), mode="r")
    lo, hi = out["intensity_range"]
    level0 = np.asarray(root["0"])
    expected0 = np.clip(np.rint((vol.astype(np.float32) - lo) / (hi - lo) * 255), 0, 255).astype(np.uint8)
    assert np.array_equal(level0, expected0)
    level1 = np.asarray(root["1"]).astype(float)
    manual = level0[:70, :150, :130].reshape(35, 2, 75, 2, 65, 2).mean(axis=(1, 3, 5))
    assert np.abs(level1 - np.rint(manual)).max() <= 1
    ms = root.attrs["multiscales"][0]
    assert ms["version"] == "0.4" and len(ms["datasets"]) == len(out["levels"])
    assert ms["datasets"][1]["coordinateTransformations"][0]["scale"] == [78.0] * 3


def test_store_is_served_with_cors(client, tmp_path):
    c, _ = client
    vol = np.arange(16 * 20 * 24, dtype=np.uint8).reshape(16, 20, 24)
    out = _upload(c, _npy_bytes(vol, tmp_path), "small.npy", chunk=1000).json()
    r = c.get(f"/volumes/{out['volume_id']}.zarr/.zattrs", headers={"Origin": "https://x.org"})
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == "*"
    assert "multiscales" in json.loads(r.text)
    r = c.get(f"/volumes/{out['volume_id']}.zarr/0/0.0.0")
    assert r.status_code == 200 and len(r.content) > 0
    page = c.get(f"/view/{out['volume_id']}")
    assert page.status_code == 200 and "Open in Neuroglancer" in page.text
    assert "small.npy" in page.text
    listing = c.get("/api/volumes").json()
    assert [v["volume_id"] for v in listing] == [out["volume_id"]]


def test_tiff_stack_is_accepted(client, tmp_path):
    tifffile = pytest.importorskip("tifffile")
    c, _ = client
    vol = (np.random.default_rng(1).random((12, 40, 40)) * 255).astype(np.uint8)
    p = tmp_path / "stack.tif"
    tifffile.imwrite(p, vol)
    r = _upload(c, p.read_bytes(), "stack.tif", chunk=5000)
    assert r.status_code == 200, r.text
    assert r.json()["shape_zyx"] == [12, 40, 40]


def test_out_of_order_and_bad_requests_are_refused(client, tmp_path):
    c, _ = client
    uid = c.post("/api/uploads").json()["upload_id"]
    assert c.put(f"/api/uploads/{uid}/1", content=b"abc").status_code == 409
    assert c.put("/api/uploads/not-an-id/0", content=b"abc").status_code == 400
    assert c.put(f"/api/uploads/{'0' * 32}/0", content=b"abc").status_code == 404
    c.put(f"/api/uploads/{uid}/0", content=b"not a volume")
    r = c.post(f"/api/uploads/{uid}/complete", json={"filename": "x.exe", "voxel_um": 1})
    assert r.status_code == 400
    r = c.post(f"/api/uploads/{uid}/complete", json={"filename": "x.npy", "voxel_um": 1})
    assert r.status_code == 422
    assert c.get("/view/" + "0" * 32).status_code == 404


def test_path_traversal_in_filename_is_harmless(client, tmp_path):
    c, service = client
    vol = np.zeros((8, 8, 8), dtype=np.uint8)
    r = _upload(c, _npy_bytes(vol, tmp_path), "../../evil.npy", chunk=10_000)
    assert r.status_code == 200
    assert r.json()["filename"] == "evil.npy"
    assert not (Path(service.DATA).parent / "evil.npy").exists()


def test_upload_token(client, tmp_path, monkeypatch):
    c, _ = client
    monkeypatch.setenv("VIEWER_TOKEN", "s3cret")
    assert c.post("/api/uploads").status_code == 401
    vol = np.zeros((8, 8, 8), dtype=np.uint8)
    r = _upload(c, _npy_bytes(vol, tmp_path), "t.npy", chunk=10_000,
                headers={"X-Viewer-Token": "s3cret"})
    assert r.status_code == 200
