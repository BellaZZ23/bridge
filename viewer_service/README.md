# Large-volume viewer service (v2)

The Streamlit app holds whole volumes in memory and sends the browser a small
copy, so it is capped at about 200 voxels a side. This service is for full
scans: it converts a scan once into a multi-resolution OME-Zarr store and
serves it so that a web viewer only fetches what is on screen.

## Run it

```
pip install -r viewer_service/requirements.txt
uvicorn viewer_service.app:app --host 0.0.0.0 --port 8600
```

Open http://localhost:8600, choose a .npy or a TIFF stack, set the voxel size
and press Upload. When the conversion finishes you get a page with an
"Open in Neuroglancer" link.

## How it works

1. The browser sends the file in 32 MB pieces (`PUT /api/uploads/{id}/{n}`),
   so it passes proxies with a per-request limit (Cloudflare's free plan
   allows 100 MB per request).
2. `pyramid.py` writes the scan as OME-Zarr (format 2, OME-NGFF 0.4) at full
   resolution plus 2x, 4x, ... binned levels, in 64-voxel chunks. It works
   slab by slab, so memory stays small however big the scan is. `.npy` files
   and uncompressed TIFFs are memory-mapped; compressed TIFFs are read whole.
3. The store is served at `/volumes/<id>.zarr/` with CORS, so Neuroglancer,
   itk-vtk-viewer or napari can read it.

## Settings

| Variable | Meaning |
| --- | --- |
| `VIEWER_PUBLIC_URL` | Address browsers use to reach the service (for the viewer links) |
| `VIEWER_DATA_DIR` | Where uploads and stores are kept |
| `VIEWER_MAX_GB` | Largest upload accepted (default 8) |
| `VIEWER_TOKEN` | If set, uploads need this token (the page has a field for it) |

## Notes

- The public Neuroglancer page (neuroglancer-demo.appspot.com) reads the store
  from your browser, so the store address must be reachable over HTTPS, for
  example through the same Cloudflare Tunnel as the app. For offline use,
  run Neuroglancer locally or open the store in napari
  (`napari --plugin napari-ome-zarr <store>`).
- Stores are not deleted automatically. Remove old ones from
  `viewer_service/data/volumes/`.
- Tests: `pytest viewer_service/tests`.
