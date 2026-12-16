"""
viewer_service/app.py
=====================
Large-volume viewer service (v2). Runs next to the Streamlit app.

    uvicorn viewer_service.app:app --host 0.0.0.0 --port 8600

What it does
------------
1. Takes uploads in chunks (default 32 MB each), so scans of several GB get
   through proxies with a per-request limit such as Cloudflare's 100 MB.
2. Converts the scan once into a multi-resolution OME-Zarr store
   (viewer_service/pyramid.py).
3. Serves the store over HTTP with CORS, so a web viewer streams only the
   resolution and region on screen.
4. Gives each volume a page with links to open it in Neuroglancer.

Endpoints
---------
    GET  /                         upload page
    POST /api/uploads              start an upload        -> {"upload_id"}
    PUT  /api/uploads/{id}/{n}     send chunk n (raw bytes, in order)
    POST /api/uploads/{id}/complete {"filename", "voxel_um"} -> volume summary
    GET  /api/volumes              list converted volumes
    GET  /view/{volume_id}         page with viewer links
    GET  /volumes/{volume_id}.zarr/...   the store itself (static, CORS)

Settings (environment variables)
--------------------------------
    VIEWER_DATA_DIR      where uploads and stores live (default: viewer_service/data)
    VIEWER_PUBLIC_URL    address the browser uses to reach this service, for the
                         viewer links (default: taken from the request)
    VIEWER_MAX_GB        largest upload accepted (default 8)
    VIEWER_TOKEN         if set, uploads need the header  X-Viewer-Token: <value>
"""
from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

try:                                   # run as a package or as a script
    from .pyramid import build_pyramid, read_summary
except ImportError:                    # pragma: no cover
    from pyramid import build_pyramid, read_summary

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("VIEWER_DATA_DIR", HERE / "data"))
UPLOADS, VOLUMES = DATA / "uploads", DATA / "volumes"
for _d in (UPLOADS, VOLUMES):
    _d.mkdir(parents=True, exist_ok=True)

MAX_BYTES = int(float(os.environ.get("VIEWER_MAX_GB", "8")) * 1024 ** 3)
MAX_CHUNK = 64 * 1024 ** 2
ALLOWED = (".npy", ".tif", ".tiff")
ID_RE = re.compile(r"^[0-9a-f]{32}$")

app = FastAPI(title="BRIDGE large-volume viewer", version="0.1")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "HEAD"],
                   allow_headers=["*"])


def _check_token(request: Request) -> None:
    token = os.environ.get("VIEWER_TOKEN", "")
    if token and request.headers.get("x-viewer-token", "") != token:
        raise HTTPException(status_code=401, detail="missing or wrong upload token")


def _upload_dir(upload_id: str) -> Path:
    if not ID_RE.match(upload_id):
        raise HTTPException(status_code=400, detail="bad upload id")
    d = UPLOADS / upload_id
    if not d.is_dir():
        raise HTTPException(status_code=404, detail="unknown upload id")
    return d


def _public_base(request: Request) -> str:
    return os.environ.get("VIEWER_PUBLIC_URL", str(request.base_url)).rstrip("/")


def neuroglancer_url(store_url: str, voxel_um: float) -> str:
    """Link that opens the store in the public Neuroglancer web app."""
    nm = float(voxel_um) * 1000.0
    state = {
        "dimensions": {"x": [nm, "nm"], "y": [nm, "nm"], "z": [nm, "nm"]},
        "layers": [{"type": "image", "name": "scan", "source": f"zarr2://{store_url}",
                    "shader": "#uicontrol invlerp normalized\nvoid main(){emitGrayscale(normalized());}"}],
        "layout": "4panel",
    }
    return "https://neuroglancer-demo.appspot.com/#!" + quote(json.dumps(state, separators=(",", ":")))


@app.post("/api/uploads")
def start_upload(request: Request):
    _check_token(request)
    upload_id = uuid.uuid4().hex
    (UPLOADS / upload_id).mkdir()
    return {"upload_id": upload_id, "max_chunk_bytes": MAX_CHUNK, "max_bytes": MAX_BYTES}


@app.put("/api/uploads/{upload_id}/{index}")
async def put_chunk(upload_id: str, index: int, request: Request):
    _check_token(request)
    d = _upload_dir(upload_id)
    expected = len(list(d.glob("part-*")))
    if index != expected:
        raise HTTPException(status_code=409, detail=f"expected chunk {expected}, got {index}")
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="empty chunk")
    if len(body) > MAX_CHUNK:
        raise HTTPException(status_code=413, detail="chunk too large")
    used = sum(p.stat().st_size for p in d.glob("part-*"))
    if used + len(body) > MAX_BYTES:
        raise HTTPException(status_code=413, detail="upload larger than the limit")
    (d / f"part-{index:06d}").write_bytes(body)
    return {"received": index, "bytes": len(body)}


@app.post("/api/uploads/{upload_id}/complete")
async def complete_upload(upload_id: str, request: Request):
    _check_token(request)
    d = _upload_dir(upload_id)
    meta = await request.json()
    name = Path(str(meta.get("filename", "scan.npy"))).name
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(status_code=400, detail=f"file type must be one of {ALLOWED}")
    try:
        voxel_um = float(meta.get("voxel_um", 1.0))
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="voxel_um must be a number")
    if not voxel_um > 0:
        raise HTTPException(status_code=400, detail="voxel_um must be positive")
    parts = sorted(d.glob("part-*"))
    if not parts:
        raise HTTPException(status_code=400, detail="no chunks received")

    assembled = d / f"source{suffix}"
    with assembled.open("wb") as out:
        for p in parts:
            with p.open("rb") as src:
                shutil.copyfileobj(src, out, length=8 * 1024 ** 2)
            p.unlink()

    volume_id = upload_id
    store = VOLUMES / f"{volume_id}.zarr"
    try:
        summary = build_pyramid(assembled, store, voxel_um=voxel_um, source_name=name)
    except Exception as exc:
        shutil.rmtree(store, ignore_errors=True)
        raise HTTPException(status_code=422, detail=f"could not read the volume: {exc}")
    finally:
        shutil.rmtree(d, ignore_errors=True)

    base = _public_base(request)
    store_url = f"{base}/volumes/{volume_id}.zarr"
    return {"volume_id": volume_id, "filename": name, **summary,
            "store_url": store_url, "view_url": f"{base}/view/{volume_id}",
            "neuroglancer_url": neuroglancer_url(store_url, voxel_um)}


@app.get("/api/volumes")
def list_volumes(request: Request):
    base = _public_base(request)
    out = []
    for store in sorted(VOLUMES.glob("*.zarr")):
        try:
            s = read_summary(store)
        except Exception:
            continue
        vid = store.stem
        out.append({"volume_id": vid, **s, "view_url": f"{base}/view/{vid}"})
    return out


@app.get("/view/{volume_id}", response_class=HTMLResponse)
def view_page(volume_id: str, request: Request):
    if not ID_RE.match(volume_id) or not (VOLUMES / f"{volume_id}.zarr").is_dir():
        raise HTTPException(status_code=404, detail="unknown volume")
    s = read_summary(VOLUMES / f"{volume_id}.zarr")
    store_url = f"{_public_base(request)}/volumes/{volume_id}.zarr"
    ng = neuroglancer_url(store_url, s["voxel_um"] or 1.0)
    levels = "".join(f"<li>level {i}: {' × '.join(str(v) for v in lv[::-1])} voxels</li>"
                     for i, lv in enumerate(s["levels"]))
    return _page(f"""
<h1>{_esc(s.get('source_name') or volume_id)}</h1>
<p>Voxel size {s['voxel_um']} µm. Stored at {len(s['levels'])} resolutions:</p>
<ul>{levels}</ul>
<p><a class="btn" href="{ng}" target="_blank" rel="noopener">Open in Neuroglancer</a></p>
<p class="small">Neuroglancer loads only the part of the volume on screen, at the
resolution it needs. The store address must be reachable from your browser
over HTTPS for the public Neuroglancer page to read it.</p>
<p class="small">Store address: <code>{_esc(store_url)}</code></p>
""")


@app.get("/", response_class=HTMLResponse)
def upload_page():
    return _page("""
<h1>Upload a large scan</h1>
<p>.npy or TIFF stack (one multi-page file). It is sent in 32 MB pieces and
converted into a multi-resolution store for streaming.</p>
<p><input type="file" id="file" accept=".npy,.tif,.tiff">
   <label>Voxel size (µm) <input type="number" id="vox" value="39" step="any" min="0"></label>
   <label>Upload token (if this server asks for one) <input type="password" id="tok"></label>
   <button id="go" class="btn">Upload</button></p>
<progress id="bar" value="0" max="1" style="width:100%"></progress>
<p id="status" class="small"></p>
<script>
const CHUNK = 32 * 1024 * 1024;
document.getElementById('go').onclick = async () => {
  const f = document.getElementById('file').files[0];
  const status = document.getElementById('status'), bar = document.getElementById('bar');
  if (!f) { status.textContent = 'Choose a file first.'; return; }
  const tok = document.getElementById('tok').value;
  const hdr = tok ? {'X-Viewer-Token': tok} : {};
  const first = await fetch('api/uploads', {method: 'POST', headers: hdr});
  if (!first.ok) { status.textContent = 'Upload refused: ' + (await first.text()); return; }
  const start = await first.json();
  const n = Math.ceil(f.size / CHUNK);
  for (let i = 0; i < n; i++) {
    const r = await fetch(`api/uploads/${start.upload_id}/${i}`,
      {method: 'PUT', headers: hdr, body: f.slice(i * CHUNK, Math.min(f.size, (i + 1) * CHUNK))});
    if (!r.ok) { status.textContent = 'Upload failed: ' + (await r.text()); return; }
    bar.value = (i + 1) / n; status.textContent = `Sent ${i + 1} of ${n} pieces`;
  }
  status.textContent = 'Converting...';
  const done = await fetch(`api/uploads/${start.upload_id}/complete`, {method: 'POST',
    headers: Object.assign({'Content-Type': 'application/json'}, hdr),
    body: JSON.stringify({filename: f.name, voxel_um: parseFloat(document.getElementById('vox').value)})});
  const j = await done.json();
  if (!done.ok) { status.textContent = 'Conversion failed: ' + j.detail; return; }
  window.location = j.view_url;
};
</script>
""")


def _esc(text: str) -> str:
    return (str(text).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;"))


def _page(body: str) -> str:
    return f"""<!doctype html><html lang="en-GB"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Large-volume viewer</title>
<style>
:root {{ --bg:#F8F7F4; --text:#1C2333; --muted:#4A5568; --accent:#1B6CA8; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#111318; --text:#E8EAF0; --muted:#9AA3B2; --accent:#5AA9E6; }} }}
body {{ margin:0; background:var(--bg); color:var(--text);
       font:16px/1.6 system-ui, sans-serif; }}
main {{ max-width:760px; margin:0 auto; padding:40px 16px; }}
.btn {{ display:inline-block; padding:10px 16px; border-radius:8px; background:var(--accent);
       color:#fff; text-decoration:none; border:0; font-weight:600; cursor:pointer; }}
.small {{ font-size:14px; color:var(--muted); }}
code {{ word-break:break-all; }}
</style></head><body><main>{body}</main></body></html>"""


# The stores themselves, served as static files (with the CORS headers above).
app.mount("/volumes", StaticFiles(directory=str(VOLUMES)), name="volumes")
