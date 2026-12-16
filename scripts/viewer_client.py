"""
scripts/viewer_client.py
========================
Send a scan from the app to the large-volume viewer service
(viewer_service/), in pieces, and return the links to view it.

Settings (environment variables):

    TRABECULAR_VIEWER_URL   address users open in their browser (for links)
    TRABECULAR_VIEWER_API   address the app server uses to reach the service,
                            if different (for example http://localhost:8600
                            when both run on the same machine)
    TRABECULAR_VIEWER_TOKEN upload token, if the service sets VIEWER_TOKEN
"""
from __future__ import annotations

import json
import os
import urllib.request

CHUNK = 32 * 1024 * 1024


def viewer_public_url() -> str:
    return os.environ.get("TRABECULAR_VIEWER_URL", "").strip().rstrip("/")


def viewer_api_url() -> str:
    return (os.environ.get("TRABECULAR_VIEWER_API", "").strip() or viewer_public_url()).rstrip("/")


def _request(method: str, url: str, data: bytes | None = None, headers: dict | None = None,
             timeout: float = 600.0) -> dict:
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    # talk to the service directly, not through any system proxy
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode() or "{}")


def send_to_viewer(data: bytes, filename: str, voxel_um: float, api: str | None = None,
                   token: str | None = None, chunk: int = CHUNK, progress=None) -> dict:
    """Upload ``data`` (the bytes of a .npy or multi-page .tif) to the viewer
    service and return its answer (volume_id, view_url, neuroglancer_url ...).

    ``progress`` is an optional callback taking a fraction between 0 and 1.
    """
    api = (api or viewer_api_url()).rstrip("/")
    if not api:
        raise RuntimeError("no viewer service configured (set TRABECULAR_VIEWER_URL)")
    token = token if token is not None else os.environ.get("TRABECULAR_VIEWER_TOKEN", "")
    headers = {"X-Viewer-Token": token} if token else {}
    start = _request("POST", f"{api}/api/uploads", b"", headers)
    uid = start["upload_id"]
    n = max(1, -(-len(data) // chunk))
    for i in range(n):
        _request("PUT", f"{api}/api/uploads/{uid}/{i}", data[i * chunk:(i + 1) * chunk],
                 dict(headers, **{"Content-Type": "application/octet-stream"}))
        if progress:
            progress((i + 1) / (n + 1))
    body = json.dumps({"filename": filename, "voxel_um": float(voxel_um)}).encode()
    out = _request("POST", f"{api}/api/uploads/{uid}/complete", body,
                   dict(headers, **{"Content-Type": "application/json"}))
    if progress:
        progress(1.0)
    # links should use the address people open, not the internal one
    public = viewer_public_url()
    if public and public != api:
        for k in ("view_url", "store_url"):
            if k in out:
                out[k] = out[k].replace(api, public, 1)
    return out
