"""
trabecular.volume_io
====================
Size limits and down-sampling for volumes that go through the dashboard.

The dashboard holds whole volumes in memory and re-runs each page on every
click, so uploads are reduced to a voxel budget when they are loaded, and the
in-browser WebGL renderer is sent a smaller 8-bit copy.

No Streamlit imports here, so everything is testable on its own.
"""
from __future__ import annotations

import base64
import os

import numpy as np

# 200^3. Above this, local-thickness morphometrics take minutes, not seconds.
DEFAULT_MAX_VOXELS = 8_000_000
# Longest edge of the copy sent to the browser (128^3 uint8 = 2 MB).
DEFAULT_WEBGL_MAX_DIM = 128


def max_voxels() -> int:
    """Voxel budget for an uploaded volume (env TRABECULAR_MAX_VOXELS)."""
    try:
        value = int(float(os.environ.get("TRABECULAR_MAX_VOXELS", DEFAULT_MAX_VOXELS)))
    except (TypeError, ValueError):
        return DEFAULT_MAX_VOXELS
    return value if value > 0 else DEFAULT_MAX_VOXELS


def cap_factor(shape, limit: int | None = None) -> int:
    """Smallest integer factor f so that the volume binned by f fits the budget."""
    limit = max_voxels() if limit is None else int(limit)
    shape = tuple(int(s) for s in shape)
    f = 1
    while np.prod([max(1, s // f) for s in shape], dtype=np.int64) > limit:
        f += 1
    return f


def dim_factor(shape, max_dim: int) -> int:
    """Smallest integer factor f so that no edge is longer than max_dim."""
    return max(1, int(np.ceil(max(int(s) for s in shape) / float(max_dim))))


def block_mean(volume: np.ndarray, f: int) -> np.ndarray:
    """Bin a 3-D volume by an integer factor using the block mean.

    Trailing voxels that do not fill a whole block are dropped. Integer inputs
    come back in the same dtype (rounded); floats come back as float32.
    """
    volume = np.asarray(volume)
    if volume.ndim != 3:
        raise ValueError(f"expected a 3-D volume, got shape {volume.shape}")
    f = int(f)
    if f <= 1:
        return volume
    nz, ny, nx = (s // f for s in volume.shape)
    if min(nz, ny, nx) < 1:
        raise ValueError(f"factor {f} is larger than the volume {volume.shape}")
    v = volume[:nz * f, :ny * f, :nx * f].reshape(nz, f, ny, f, nx, f)
    out = v.mean(axis=(1, 3, 5), dtype=np.float32)
    if np.issubdtype(volume.dtype, np.integer) or volume.dtype == bool:
        return np.rint(out).astype(volume.dtype if volume.dtype != bool else np.uint8)
    return out


def downsample_mask(mask: np.ndarray, f: int) -> np.ndarray:
    """Bin a binary mask by f: a block is bone when at least half of it is.

    Accepts 0/1, 0/255 or boolean masks and returns uint8 0/1.
    """
    mask = np.asarray(mask)
    binary = (mask > (127 if mask.max() > 1 else 0)).astype(np.float32)
    if int(f) <= 1:
        return binary.astype(np.uint8)
    return (block_mean(binary, f) >= 0.5).astype(np.uint8)


def downsample_to_cap(volume: np.ndarray, limit: int | None = None):
    """Return (volume, factor); the volume is binned only if over the budget."""
    f = cap_factor(volume.shape, limit)
    return (block_mean(volume, f) if f > 1 else volume), f


def to_unit_uint8(volume: np.ndarray) -> np.ndarray:
    """Scale any volume to uint8 0..255 (masks become 0/255)."""
    v = np.asarray(volume)
    if v.dtype == bool:
        return v.astype(np.uint8) * 255
    vmin, vmax = float(v.min()), float(v.max())
    if vmax <= vmin:
        return np.zeros(v.shape, dtype=np.uint8)
    if v.dtype == np.uint8 and vmax > 1:
        return v
    return np.rint((v.astype(np.float32) - vmin) / (vmax - vmin) * 255.0).astype(np.uint8)


def webgl_payload(volume: np.ndarray, max_dim: int = DEFAULT_WEBGL_MAX_DIM) -> dict:
    """Pack a (Z, Y, X) volume for the WebGL renderer.

    The volume is binned so its longest edge is at most ``max_dim`` and scaled
    to 8 bits. It is then re-ordered so the specimen Z axis is "up" in the
    viewer: texture x = X, texture y = Z, texture z = -Y (the flip keeps the
    result a rotation, not a mirror image).

    Returns a dict with base64 data, texture dimensions (nx, ny, nz as the
    renderer sees them) and the down-sampling factor.
    """
    volume = np.asarray(volume)
    if volume.ndim != 3:
        raise ValueError(f"expected a 3-D volume, got shape {volume.shape}")
    f = dim_factor(volume.shape, max_dim)
    is_mask = volume.dtype == bool or float(volume.max()) <= 1.0
    if is_mask:
        # A binned mask is a 0..1 bone fraction, which gives smooth isosurfaces.
        small = block_mean(volume.astype(np.float32), f)
        u8 = np.rint(np.clip(small, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        u8 = to_unit_uint8(block_mean(volume, f))
    tex = np.ascontiguousarray(u8.transpose(1, 0, 2)[::-1])   # (depth, height, width)
    depth, height, width = tex.shape
    return {
        "b64": base64.b64encode(tex.tobytes()).decode("ascii"),
        "nx": int(width), "ny": int(height), "nz": int(depth),
        "factor": int(f),
    }


# ── Reading uploaded scans ───────────────────────────────────────────────────
# These take file-like objects with a ``name`` (Streamlit's UploadedFile,
# an open file, or io.BytesIO with a name attribute set).

def _natural_key(name: str):
    """Sort 'slice_2.tif' before 'slice_10.tif' (plain sorting does not)."""
    import re
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(name))]


def _file_bytes(f) -> bytes:
    """All bytes of an uploaded file, even if it was read before."""
    if hasattr(f, "getvalue"):
        return f.getvalue()
    if hasattr(f, "seek"):
        f.seek(0)
    return f.read()


def _tiff_frames(fileobj) -> list:
    from PIL import Image
    img = Image.open(fileobj)
    frames = []
    for i in range(getattr(img, "n_frames", 1)):
        img.seek(i)
        frames.append(np.array(img))
    return frames


def read_tiff_files(files) -> np.ndarray:
    """Stack of TIFF files (one slice each, or multi-page), in natural name order."""
    import io
    slices = []
    for f in sorted(files, key=lambda x: _natural_key(x.name)):
        slices.extend(_tiff_frames(io.BytesIO(_file_bytes(f))))
    return np.stack(slices, axis=0)


def read_tiff_zip(file) -> np.ndarray:
    """ZIP of TIFF slices, in natural name order (macOS '__MACOSX' entries skipped)."""
    import io
    import zipfile
    slices = []
    with zipfile.ZipFile(io.BytesIO(_file_bytes(file))) as zf:
        names = sorted((n for n in zf.namelist()
                        if n.lower().endswith((".tif", ".tiff"))
                        and not n.startswith("__") and "/__MACOSX/" not in n),
                       key=_natural_key)
        for name in names:
            slices.extend(_tiff_frames(io.BytesIO(zf.read(name))))
    return np.stack(slices, axis=0)


def read_nifti(file) -> np.ndarray:
    """NIfTI volume as (Z, Y, X).

    nibabel needs a real file. The temporary file is closed before nibabel
    opens it and removed afterwards, which also works on Windows (an open
    NamedTemporaryFile cannot be opened a second time there).
    """
    import os
    import tempfile
    import nibabel as nib
    name = str(getattr(file, "name", "scan.nii"))
    suffix = ".nii.gz" if name.lower().endswith(".nii.gz") else ".nii"
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as tmp:
            tmp.write(_file_bytes(file))
        data = np.asarray(nib.load(path).dataobj)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    if data.ndim == 3:
        data = np.transpose(data, (2, 1, 0))
    return data


def read_npy(file) -> np.ndarray:
    import io
    return np.load(io.BytesIO(_file_bytes(file)), allow_pickle=False)


def normalise_to_uint8(volume: np.ndarray) -> np.ndarray:
    """Percentile-clip (0.5-99.5) and rescale any dtype to uint8."""
    volume = np.asarray(volume)
    if volume.dtype == np.uint8:
        return volume
    vmin = np.percentile(volume, 0.5)
    vmax = np.percentile(volume, 99.5)
    if vmax > vmin:
        clipped = np.clip(volume.astype(np.float32), vmin, vmax)
        return ((clipped - vmin) / (vmax - vmin) * 255).astype(np.uint8)
    return np.zeros_like(volume, dtype=np.uint8)


# ── DICOM ────────────────────────────────────────────────────────────────────
# One multi-frame file (as many micro-CT systems export) or a series of
# single-slice files, uploaded directly or in a ZIP. Needs pydicom.

def _pydicom():
    try:
        import pydicom
    except ImportError as exc:                                   # pragma: no cover
        raise ImportError("Reading DICOM needs pydicom: pip install pydicom") from exc
    return pydicom


def _dicom_datasets(files, stop_before_pixels=False):
    """(name, dataset) for every DICOM file, expanding ZIPs; non-DICOM skipped."""
    import io
    import zipfile
    pydicom = _pydicom()
    out = []
    for f in files:
        data = _file_bytes(f)
        name = str(getattr(f, "name", "scan.dcm"))
        if zipfile.is_zipfile(io.BytesIO(data)):
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for n in zf.namelist():
                    if n.endswith("/") or n.startswith("__") or "/__MACOSX/" in n:
                        continue
                    try:
                        out.append((n, pydicom.dcmread(io.BytesIO(zf.read(n)),
                                                       stop_before_pixels=stop_before_pixels)))
                    except Exception:
                        continue
            continue
        try:
            out.append((name, pydicom.dcmread(io.BytesIO(data), stop_before_pixels=stop_before_pixels,
                                              force=name.lower().endswith((".dcm", ".dicom", ".ima")))))
        except Exception:
            continue
    out = [(n, ds) for n, ds in out if "Rows" in ds]       # image objects only
    if not out:
        raise ValueError("no readable DICOM images found in the upload")
    return out


def _slice_order(named):
    """Sort single-slice datasets along the stack: position, then instance
    number, then natural file-name order."""
    def key(item):
        name, ds = item
        pos = getattr(ds, "ImagePositionPatient", None)
        ori = getattr(ds, "ImageOrientationPatient", None)
        if pos is not None and ori is not None and len(ori) == 6:
            normal = np.cross(np.asarray(ori[:3], float), np.asarray(ori[3:], float))
            return (0, float(np.dot(normal, np.asarray(pos, float))), 0, [])
        inst = getattr(ds, "InstanceNumber", None)
        if inst is not None:
            return (1, 0.0, int(inst), [])
        return (2, 0.0, 0, _natural_key(name))
    return sorted(named, key=key)


def _rescaled(ds):
    # some micro-CT exports (e.g. Scanco) write the non-standard value
    # "MONOCHROME"; greyscale data is MONOCHROME2 unless stated otherwise
    if str(getattr(ds, "PhotometricInterpretation", "")).strip() == "MONOCHROME":
        ds.PhotometricInterpretation = "MONOCHROME2"
    arr = ds.pixel_array
    slope = float(getattr(ds, "RescaleSlope", 1) or 1)
    inter = float(getattr(ds, "RescaleIntercept", 0) or 0)
    if slope != 1 or inter != 0:
        arr = arr.astype(np.float32) * slope + inter
    return arr


def read_dicom(files) -> np.ndarray:
    """DICOM volume as (Z, Y, X): one multi-frame file, or a slice series."""
    files = list(files) if isinstance(files, (list, tuple)) else [files]
    named = _dicom_datasets(files)
    if len(named) == 1:
        arr = _rescaled(named[0][1])
        if arr.ndim == 2:
            arr = arr[None]
        if arr.ndim != 3:
            raise ValueError(f"DICOM pixel data has shape {arr.shape}; expected a 3-D stack")
        return arr
    slices = [_rescaled(ds) for _, ds in _slice_order(named)]
    shapes = {s.shape for s in slices}
    if len(shapes) != 1:
        raise ValueError(f"DICOM slices differ in size: {sorted(shapes)}")
    stack = np.stack(slices, axis=0)
    return stack.reshape((-1,) + stack.shape[-2:])        # multi-frame slices too


def dicom_voxel_um(files):
    """Voxel size (z, y, x) in µm from the DICOM header, or None.

    Pixel Spacing gives y and x; Spacing Between Slices, the gap between
    slice positions, or Slice Thickness gives z. Many micro-CT exports leave
    a placeholder of exactly 1 mm (with no modality-specific tags); that is
    reported as None so the user is asked for the real value.
    """
    files = list(files) if isinstance(files, (list, tuple)) else [files]
    try:
        named = _dicom_datasets(files, stop_before_pixels=True)
    except Exception:
        return None
    ds = _slice_order(named)[0][1]
    ps = getattr(ds, "PixelSpacing", None)
    if ps is None:
        shared = getattr(ds, "SharedFunctionalGroupsSequence", None)
        try:
            ps = shared[0].PixelMeasuresSequence[0].PixelSpacing
        except Exception:
            ps = None
    if ps is None or len(ps) < 2:
        return None
    y, x = float(ps[0]), float(ps[1])
    z = getattr(ds, "SpacingBetweenSlices", None) or getattr(ds, "SliceThickness", None)
    if z is None and len(named) > 1:
        try:
            p = [_slice_order(named)[i][1].ImagePositionPatient for i in (0, 1)]
            z = float(np.linalg.norm(np.asarray(p[1], float) - np.asarray(p[0], float)))
        except Exception:
            z = None
    z = float(z) if z else x
    if (y, x) == (1.0, 1.0) and z == 1.0:
        return None                                   # placeholder, not a real size
    return (z * 1000.0, y * 1000.0, x * 1000.0)


# ── Any supported format ─────────────────────────────────────────────────────

UPLOAD_TYPES = ["tif", "tiff", "zip", "dcm", "nii", "gz", "npy"]


def read_any(files):
    """Read an upload of any supported format, chosen from the file names.

    ``files`` is one file or a list (TIFF slices or a DICOM series). Returns
    ``(volume (Z, Y, X), voxel_um or None)``; the voxel size is only known
    for DICOM headers that carry a real one.
    """
    files = list(files) if isinstance(files, (list, tuple)) else [files]
    if not files:
        raise ValueError("No file was uploaded.")
    names = [str(getattr(f, "name", "")).lower() for f in files]
    first = names[0]
    if first.endswith((".nii", ".nii.gz")):
        return read_nifti(files[0]), None
    if first.endswith(".npy"):
        return read_npy(files[0]), None
    if all(n.endswith((".tif", ".tiff")) for n in names):
        return read_tiff_files(files), None
    if first.endswith(".zip"):
        import io
        import zipfile
        with zipfile.ZipFile(io.BytesIO(_file_bytes(files[0]))) as zf:
            has_tiff = any(n.lower().endswith((".tif", ".tiff")) for n in zf.namelist())
        if has_tiff:
            return read_tiff_zip(files[0]), None
    vox = dicom_voxel_um(files)
    vol = read_dicom(files)
    if vox is not None:
        vox = float(np.mean(vox)) if np.ndim(vox) else float(vox)
    return vol, vox


def is_two_level(volume) -> bool:
    """True when the volume has exactly two grey levels, i.e. it is already a mask."""
    v = np.asarray(volume)
    lo, hi = v.min(), v.max()
    return bool(hi > lo and not np.any((v != lo) & (v != hi)))


def binarise(volume, threshold):
    # A segmented scan (two grey levels, such as 0 and 255) is used as it is:
    # Otsu puts its threshold on the lower level, and ">=" would then mark
    # every voxel as bone.
    v = np.asarray(volume)
    if is_two_level(v):
        return (v == v.max()).astype(np.uint8)
    return (v >= threshold).astype(np.uint8)
