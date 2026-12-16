"""The app's client (scripts/viewer_client.py) against a real running service."""
import importlib
import io
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("fastapi")
uvicorn = pytest.importorskip("uvicorn")
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("VIEWER_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv("VIEWER_TOKEN", raising=False)
    import viewer_service.app as service
    service = importlib.reload(service)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(service.app, host="127.0.0.1", port=port, log_level="error"))
    t = threading.Thread(target=srv.run, daemon=True); t.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True; t.join(5)


def test_send_to_viewer_in_chunks(server, monkeypatch):
    monkeypatch.setenv("TRABECULAR_VIEWER_URL", "https://viewer.example.org")
    monkeypatch.setenv("TRABECULAR_VIEWER_API", server)
    import viewer_client
    vol = np.random.default_rng(0).integers(0, 4000, size=(40, 70, 60)).astype(np.uint16)
    buf = io.BytesIO(); np.save(buf, vol)
    seen = []
    out = viewer_client.send_to_viewer(buf.getvalue(), "scan.npy", 39.0, chunk=50_000,
                                       progress=seen.append)
    assert out["shape_zyx"] == [40, 70, 60]
    assert out["view_url"].startswith("https://viewer.example.org/view/")    # public address
    assert seen[-1] == 1.0 and len(seen) > 5


def test_no_viewer_configured(monkeypatch):
    monkeypatch.delenv("TRABECULAR_VIEWER_URL", raising=False)
    monkeypatch.delenv("TRABECULAR_VIEWER_API", raising=False)
    import viewer_client
    with pytest.raises(RuntimeError):
        viewer_client.send_to_viewer(b"x", "a.npy", 1.0)
