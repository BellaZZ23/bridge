"""
viewer_service/pyramid.py
=========================
Turn a large 3-D volume into a multi-resolution OME-Zarr store that a web
viewer (Neuroglancer, itk-vtk-viewer, napari) can stream: it only fetches the
resolution and the region on screen, so the whole volume never has to fit in
the browser or in this server's memory.

Layout written (OME-NGFF 0.4, Zarr format 2):

    <name>.zarr/
        .zgroup, .zattrs        "multiscales" metadata with voxel sizes
        0/                      full resolution, (z, y, x)
        1/                      2x binned in each direction
        2/ ...                  until the longest edge is <= min_edge

The work is done in blocks one chunk deep (z) and one chunk wide (y), so
memory stays at a few MB per block however large the volume is.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CHUNK = 64          # chunk edge in voxels; 64^3 uint8 = 256 kB per chunk
MIN_EDGE = 64       # stop adding levels once the longest edge is this small


def _open_source(path: Path):
    """Open an .npy (memory-mapped) or a TIFF stack (memory-mapped if possible)."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path, mmap_mode="r")
    if suffix in (".tif", ".tiff"):
        import tifffile
        try:
            return tifffile.memmap(path, mode="r")
        except Exception:
            return tifffile.imread(path)
    raise ValueError(f"unsupported file type {suffix!r}; use .npy or .tif")


def _intensity_range(vol, step: int = 4) -> tuple[float, float]:
    """0.5 and 99.5 percentiles from a sparse sample (cheap on huge volumes)."""
    sample = np.asarray(vol[::step, ::step, ::step], dtype=np.float32)
    lo, hi = np.percentile(sample, [0.5, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def _to_uint8(block, lo: float, hi: float) -> np.ndarray:
    b = (np.asarray(block, dtype=np.float32) - lo) / (hi - lo)
    return np.clip(np.rint(b * 255.0), 0, 255).astype(np.uint8)


def _bin2(block: np.ndarray) -> np.ndarray:
    """2x block mean in each direction (trailing odd voxels dropped)."""
    z, y, x = (s // 2 for s in block.shape)
    b = block[:2 * z, :2 * y, :2 * x].astype(np.float32)
    b = b.reshape(z, 2, y, 2, x, 2).mean(axis=(1, 3, 5))
    return np.rint(b).astype(np.uint8)


def level_shapes(shape, min_edge: int = MIN_EDGE):
    shapes = [tuple(int(s) for s in shape)]
    while max(shapes[-1]) > min_edge and min(shapes[-1]) >= 4:
        shapes.append(tuple(s // 2 for s in shapes[-1]))
    return shapes


def build_pyramid(source: Path, out_dir: Path, voxel_um: float = 1.0,
                  chunk: int = CHUNK, min_edge: int = MIN_EDGE,
                  source_name: str | None = None) -> dict:
    """Write ``source`` (3-D .npy or TIFF stack) as a multi-resolution store.

    Values are scaled to 8 bits using the 0.5-99.5 percentile range.
    Returns a summary dict (shape, levels, voxel size, intensity range).
    """
    import zarr

    source, out_dir = Path(source), Path(out_dir)
    vol = _open_source(source)
    if vol.ndim != 3:
        raise ValueError(f"expected a 3-D volume, got shape {vol.shape}")
    lo, hi = _intensity_range(vol)
    shapes = level_shapes(vol.shape, min_edge)

    root = zarr.open_group(str(out_dir), mode="w", zarr_format=2)
    arrays = []
    for lvl, shp in enumerate(shapes):
        arrays.append(root.create_array(
            str(lvl), shape=shp, dtype="uint8",
            chunks=tuple(min(chunk, s) for s in shp), fill_value=0))

    # Work in blocks one chunk deep in z and one chunk wide in y (and the full
    # width in x), so memory stays at a few MB per block whatever the size.
    def blocks(shape):
        for z0 in range(0, shape[0], chunk):
            for y0 in range(0, shape[1], chunk):
                yield z0, min(z0 + chunk, shape[0]), y0, min(y0 + chunk, shape[1])

    # level 0: copy, converting to 8 bits
    for z0, z1, y0, y1 in blocks(shapes[0]):
        arrays[0][z0:z1, y0:y1] = _to_uint8(vol[z0:z1, y0:y1], lo, hi)

    # coarser levels: 2x block mean of the level above
    for lvl in range(1, len(shapes)):
        above, here, shp = arrays[lvl - 1], arrays[lvl], shapes[lvl]
        for z0, z1, y0, y1 in blocks(shp):
            src = np.asarray(above[2 * z0:2 * z1, 2 * y0:2 * y1, :2 * shp[2]])
            here[z0:z1, y0:y1] = _bin2(src)

    um = float(voxel_um)
    root.attrs["multiscales"] = [{
        "version": "0.4",
        "name": out_dir.stem,
        "axes": [{"name": a, "type": "space", "unit": "micrometer"} for a in ("z", "y", "x")],
        "datasets": [{
            "path": str(lvl),
            "coordinateTransformations": [
                {"type": "scale", "scale": [um * 2 ** lvl] * 3},
                {"type": "translation", "translation": [um * (2 ** lvl - 1) / 2.0] * 3},
            ],
        } for lvl in range(len(shapes))],
        "type": "mean",
    }]
    root.attrs["trabecular"] = {"source_name": source_name or source.name, "intensity_range": [lo, hi],
                                "voxel_um": um}
    return {"shape_zyx": list(shapes[0]), "levels": [list(s) for s in shapes],
            "voxel_um": um, "intensity_range": [lo, hi]}


def read_summary(store: Path) -> dict:
    attrs = json.loads((Path(store) / ".zattrs").read_text())
    ms = attrs["multiscales"][0]
    levels = []
    for d in ms["datasets"]:
        z = json.loads((Path(store) / d["path"] / ".zarray").read_text())
        levels.append(z["shape"])
    return {"levels": levels, "voxel_um": attrs.get("trabecular", {}).get("voxel_um"),
            "source_name": attrs.get("trabecular", {}).get("source_name")}
