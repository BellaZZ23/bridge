"""Tests for trabecular.volume_io: upload size cap, WebGL packing, DICOM."""
import base64
import io

import numpy as np
import pytest

from trabecular.volume_io import (
    block_mean, cap_factor, dim_factor, downsample_mask, downsample_to_cap,
    max_voxels, webgl_payload, DEFAULT_MAX_VOXELS,
)
from trabecular import volume_io


def test_cap_factor_is_one_under_the_limit():
    assert cap_factor((100, 100, 100), 1_000_000) == 1


def test_cap_factor_is_smallest_that_fits():
    # 300^3 = 27M; /2 -> 150^3 = 3.4M (too big); /3 -> 100^3 = 1M (fits)
    assert cap_factor((300, 300, 300), 1_000_000) == 3
    assert cap_factor((400, 300, 50), 1_000_000) == 2


def test_max_voxels_reads_environment(monkeypatch):
    monkeypatch.delenv("TRABECULAR_MAX_VOXELS", raising=False)
    assert max_voxels() == DEFAULT_MAX_VOXELS
    monkeypatch.setenv("TRABECULAR_MAX_VOXELS", "1e6")
    assert max_voxels() == 1_000_000
    monkeypatch.setenv("TRABECULAR_MAX_VOXELS", "nonsense")
    assert max_voxels() == DEFAULT_MAX_VOXELS


def test_block_mean_values_shape_and_dtype():
    v = np.arange(4 * 4 * 4, dtype=np.uint8).reshape(4, 4, 4)
    out = block_mean(v, 2)
    assert out.shape == (2, 2, 2)
    assert out.dtype == np.uint8
    assert out[0, 0, 0] == round(float(v[:2, :2, :2].mean()))
    f = block_mean(v.astype(np.float64), 2)
    assert f.dtype == np.float32
    assert f[1, 1, 1] == pytest.approx(v[2:, 2:, 2:].mean())


def test_block_mean_drops_incomplete_blocks_and_keeps_the_mean():
    rng = np.random.default_rng(0)
    v = rng.integers(0, 255, size=(9, 10, 11)).astype(np.uint8)
    out = block_mean(v, 2)
    assert out.shape == (4, 5, 5)
    assert out.mean() == pytest.approx(v[:8, :10, :10].mean(), abs=0.5)


def test_block_mean_factor_one_returns_input():
    v = np.zeros((3, 3, 3), dtype=np.uint8)
    assert block_mean(v, 1) is v


def test_block_mean_rejects_bad_input():
    with pytest.raises(ValueError):
        block_mean(np.zeros((4, 4)), 2)
    with pytest.raises(ValueError):
        block_mean(np.zeros((2, 8, 8)), 4)


def test_downsample_mask_majority_and_255_input():
    m = np.zeros((4, 4, 4), dtype=np.uint8)
    m[:2, :2, :2] = 255            # one full block
    m[2, 2, 2] = 255               # one voxel of another block
    out = downsample_mask(m, 2)
    assert out.dtype == np.uint8
    assert out.shape == (2, 2, 2)
    assert out[0, 0, 0] == 1 and out.sum() == 1
    # a segmented scan (two grey levels) is used as a mask, not thresholded at its lower level
    from trabecular.volume_io import binarise, is_two_level
    m = (np.arange(64).reshape(4, 4, 4) % 3 == 0).astype(np.uint8) * 255
    assert is_two_level(m) and np.array_equal(binarise(m, 0), (m > 0).astype(np.uint8))
    g = np.arange(64, dtype=np.uint8).reshape(4, 4, 4)
    assert not is_two_level(g) and binarise(g, 32).sum() == 32


def test_downsample_mask_preserves_bone_fraction_roughly():
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(1)
    f = gaussian_filter(rng.standard_normal((64, 64, 64)), 4.0)
    m = (f > np.quantile(f, 0.7)).astype(np.uint8)
    out = downsample_mask(m, 2)
    assert abs(out.mean() - m.mean()) < 0.02


def test_downsample_to_cap():
    v = np.ones((40, 40, 40), dtype=np.uint8)
    out, f = downsample_to_cap(v, 10_000)
    assert f == 2 and out.shape == (20, 20, 20)
    same, f1 = downsample_to_cap(v, 1_000_000)
    assert f1 == 1 and same is v


def test_dim_factor():
    assert dim_factor((128, 128, 40), 128) == 1
    assert dim_factor((200, 100, 50), 128) == 2


def test_webgl_payload_orientation_and_size():
    # (Z, Y, X) = (4, 6, 8); mark one voxel and find it in the texture
    v = np.zeros((4, 6, 8), dtype=np.uint8)
    v[3, 1, 5] = 200               # z=3, y=1, x=5
    pay = webgl_payload(v, max_dim=64)
    assert (pay["nx"], pay["ny"], pay["nz"], pay["factor"]) == (8, 4, 6, 1)
    raw = np.frombuffer(base64.b64decode(pay["b64"]), dtype=np.uint8)
    tex = raw.reshape(pay["nz"], pay["ny"], pay["nx"])   # (depth, height, width)
    # texture x = X, texture y = Z, texture z = reversed Y
    assert tex[6 - 1 - 1, 3, 5] == 200
    assert np.count_nonzero(tex) == 1


def test_webgl_payload_bins_large_volumes_and_scales_masks():
    m = np.zeros((40, 300, 300), dtype=bool)
    m[:, :150, :] = True
    pay = webgl_payload(m, max_dim=128)
    assert pay["factor"] == 3
    assert (pay["nx"], pay["ny"], pay["nz"]) == (100, 13, 100)
    raw = np.frombuffer(base64.b64decode(pay["b64"]), dtype=np.uint8)
    assert raw.size == 100 * 13 * 100
    assert raw.max() == 255 and raw.min() == 0
    assert raw.mean() / 255 == pytest.approx(0.5, abs=0.01)


# ── Readers ──────────────────────────────────────────────────────────────────
import io as _io

from trabecular.volume_io import (
    read_tiff_files, read_tiff_zip, read_nifti, read_npy, normalise_to_uint8,
)


def _named(data: bytes, name: str):
    f = _io.BytesIO(data)
    f.name = name
    return f


def _tiff_bytes(arr2d):
    from PIL import Image
    buf = _io.BytesIO()
    Image.fromarray(arr2d).save(buf, format="TIFF")
    return buf.getvalue()


def test_tiff_slices_are_stacked_in_natural_order():
    slices = [np.full((4, 5), k, dtype=np.uint8) for k in range(12)]
    files = [_named(_tiff_bytes(s), f"slice_{k}.tif") for k, s in enumerate(slices)]
    files.reverse()
    vol = read_tiff_files(files)
    assert vol.shape == (12, 4, 5)
    assert [int(v) for v in vol[:, 0, 0]] == list(range(12))   # 2 before 10


def test_tiff_zip_in_natural_order_and_readable_twice():
    import zipfile
    buf = _io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for k in (10, 2, 1):
            zf.writestr(f"stack/img{k}.tif", _tiff_bytes(np.full((3, 3), k, dtype=np.uint16)))
        zf.writestr("__MACOSX/stack/._img1.tif", b"junk")
    f = _named(buf.getvalue(), "stack.zip")
    first = read_tiff_zip(f)
    again = read_tiff_zip(f)                                # file already read once
    assert [int(v) for v in first[:, 0, 0]] == [1, 2, 10]
    assert np.array_equal(first, again)


def test_npy_and_nifti_round_trip(tmp_path):
    vol = np.random.default_rng(0).integers(0, 1000, size=(6, 7, 8)).astype(np.int16)
    buf = _io.BytesIO(); np.save(buf, vol)
    assert np.array_equal(read_npy(_named(buf.getvalue(), "v.npy")), vol)
    nib = pytest.importorskip("nibabel")
    path = tmp_path / "v.nii.gz"
    nib.save(nib.Nifti1Image(np.transpose(vol, (2, 1, 0)), np.eye(4)), str(path))
    out = read_nifti(_named(path.read_bytes(), "v.nii.gz"))
    assert np.array_equal(out, vol)                         # back in (Z, Y, X)


def test_normalise_to_uint8():
    vol = np.linspace(0, 1000, 2000).reshape(10, 10, 20)
    out = normalise_to_uint8(vol)
    assert out.dtype == np.uint8 and out.min() == 0 and out.max() == 255
    u8 = np.zeros((2, 2, 2), dtype=np.uint8)
    assert normalise_to_uint8(u8) is u8
    assert normalise_to_uint8(np.ones((2, 2, 2))).max() == 0


# ── DICOM ────────────────────────────────────────────────────────────────────

def _dicom_bytes(arr, spacing=None, position=None, instance=None):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "OT"
    a = np.asarray(arr, dtype=np.uint16)
    if a.ndim == 3:
        ds.NumberOfFrames = a.shape[0]
    ds.Rows, ds.Columns = a.shape[-2:]
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    if spacing is not None:
        ds.PixelSpacing = [spacing[1], spacing[2]]
        ds.SpacingBetweenSlices = spacing[0]
    if position is not None:
        ds.ImagePositionPatient = [0.0, 0.0, float(position)]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    if instance is not None:
        ds.InstanceNumber = instance
    ds.PixelData = a.tobytes()
    buf = io.BytesIO()
    pydicom.dcmwrite(buf, ds, enforce_file_format=True) if "enforce_file_format" in \
        pydicom.dcmwrite.__code__.co_varnames else pydicom.dcmwrite(buf, ds, write_like_original=False)
    return buf.getvalue()


def _named(data, name):
    b = io.BytesIO(data)
    b.name = name
    return b


def test_dicom_multiframe_and_header_spacing():
    vol = (np.arange(4 * 5 * 6).reshape(4, 5, 6) * 10).astype(np.uint16)
    f = _named(_dicom_bytes(vol, spacing=(0.039, 0.039, 0.039)), "scan.dcm")
    out = volume_io.read_dicom([f])
    assert np.array_equal(out, vol)
    assert volume_io.dicom_voxel_um([f]) == pytest.approx((39.0, 39.0, 39.0))


def test_dicom_series_is_ordered_by_position_not_upload_order():
    vol = np.random.default_rng(0).integers(0, 4000, (5, 6, 7)).astype(np.uint16)
    files = [_named(_dicom_bytes(vol[z], spacing=(0.02, 0.01, 0.01), position=2.0 * z), f"s{z}.dcm")
             for z in (3, 0, 4, 1, 2)]
    out = volume_io.read_dicom(files)
    assert np.array_equal(out, vol)
    assert volume_io.dicom_voxel_um(files) == pytest.approx((20.0, 10.0, 10.0))


def test_dicom_zip_and_placeholder_spacing():
    import zipfile
    vol = np.random.default_rng(1).integers(0, 4000, (3, 4, 4)).astype(np.uint16)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for z in (2, 0, 1):
            zf.writestr(f"series/IMG{z:03d}", _dicom_bytes(vol[z], spacing=(1, 1, 1), instance=z + 1))
        zf.writestr("series/readme.txt", "not dicom")
    f = _named(buf.getvalue(), "series.zip")
    assert np.array_equal(volume_io.read_dicom([f]), vol)
    assert volume_io.dicom_voxel_um([f]) is None       # 1 mm placeholder


def test_dicom_rejects_non_dicom():
    with pytest.raises(ValueError):
        volume_io.read_dicom([_named(b"not a dicom file", "x.dcm")])
