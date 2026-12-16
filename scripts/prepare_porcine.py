"""
Prepare the Sheffield porcine vertebra scans (Palanca, Oliviero and Dall'Ara,
2022; ORDA doi:10.15131/shef.data.16732441) for the loaded case study.

Reads the unloaded (50 N) and loaded (6,500 N) DICOM of one specimen and
writes, next to them in data/porcine_vertebra/:
  <name>_bin2.npy     the scan binned twofold (78 um voxels, float32), small
                      enough to transfer, used to choose the trabecular region
  <name>_preview.png  three orthogonal mid-slices
  info.json           shape, voxel size and grey-level range of each scan

    python scripts/prepare_porcine.py --folder data/porcine_vertebra

With --crop z0 z1 y0 y1 x0 x1 (full-resolution voxels) it instead cuts that
region from every scan and saves <name>_voi.npy (uint8). --offset dz dy dx
shifts the region for the loaded scan(s) by the rigid motion of the bone, so
that the two crops hold the same material; the offset is stored in
voi.json and must be added back to the measured displacements.

    python scripts/prepare_porcine.py --folder data/porcine_vertebra \
        --crop 300 660 200 460 520 820 --offset -10 -2 4
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def bin2(v):
    z, y, x = (n // 2 * 2 for n in v.shape)
    return v[:z, :y, :x].reshape(z // 2, 2, y // 2, 2, x // 2, 2).mean(axis=(1, 3, 5), dtype=np.float32)


def main(argv=None):
    from trabecular.volume_io import dicom_voxel_um, read_dicom
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default=str(ROOT / "data" / "porcine_vertebra"))
    ap.add_argument("--crop", nargs=6, type=int, default=None, metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"))
    ap.add_argument("--offset", nargs=3, type=int, default=[0, 0, 0], metavar=("DZ", "DY", "DX"),
                    help="shift of the region in scans whose name contains 'loaded'")
    a = ap.parse_args(argv)
    folder = Path(a.folder)
    if a.crop:
        z0, z1, y0, y1, x0, x1 = a.crop
        meta = {"crop_zyx": a.crop, "offset_loaded_zyx": a.offset, "files": {}}
        for f in sorted(glob.glob(str(folder / "*.dcm"))):
            name = Path(f).stem
            dz, dy, dx = a.offset if "loaded" in name and "unloaded" not in name else (0, 0, 0)
            print(f"cropping {name} with offset {(dz, dy, dx)} ...", flush=True)
            with open(f, "rb") as fh:
                vol = read_dicom([fh])
            voi = np.asarray(vol[z0 + dz:z1 + dz, y0 + dy:y1 + dy, x0 + dx:x1 + dx])
            voi = np.clip(np.rint(voi), 0, 255).astype(np.uint8)
            np.save(folder / f"{name}_voi.npy", voi)
            meta["files"][name] = {"offset_zyx": [dz, dy, dx], "shape_zyx": list(voi.shape)}
            del vol
        (folder / "voi.json").write_text(json.dumps(meta, indent=1))
        print(f"written to {folder}")
        return
    info = {}
    for f in sorted(glob.glob(str(folder / "*.dcm"))):
        name = Path(f).stem
        print(f"reading {name} ...", flush=True)
        with open(f, "rb") as fh:
            vol = read_dicom([fh])
        with open(f, "rb") as fh:
            vox = dicom_voxel_um([fh])
        vol = np.asarray(vol, dtype=np.float32)
        info[name] = {"shape_zyx": list(vol.shape), "voxel_um": vox,
                      "min": float(vol.min()), "max": float(vol.max()),
                      "p1": float(np.percentile(vol[::4, ::4, ::4], 1)),
                      "p99": float(np.percentile(vol[::4, ::4, ::4], 99))}
        print(name, info[name], flush=True)
        b = bin2(vol)
        np.save(folder / f"{name}_bin2.npy", b)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(15, 5))
        z, y, x = (n // 2 for n in b.shape)
        for k, (img, t) in enumerate(((b[z], f"axial z={2*z}"), (b[:, y], f"coronal y={2*y}"), (b[:, :, x], f"sagittal x={2*x}"))):
            ax[k].imshow(img, cmap="gray", origin="lower")
            ax[k].set_title(t)
        fig.suptitle(f"{name} (binned twofold; coordinates in full-resolution voxels)")
        fig.tight_layout()
        fig.savefig(folder / f"{name}_preview.png", dpi=110)
        plt.close(fig)
        del vol, b
    (folder / "info.json").write_text(json.dumps(info, indent=1))
    print(f"written to {folder}")


if __name__ == "__main__":
    main()
