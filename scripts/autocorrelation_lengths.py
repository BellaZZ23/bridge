"""
Characteristic texture lengths of the DVC images, as in DVC Challenge 2.0
(Tong et al., 2026): the 3-D autocorrelation of the grey levels of a cubic
region, averaged over directions, and the distances at which it falls to 1/e
(feature scale) and to 0.10 (mesoscale). These lengths guide the choice of
DVC sub-volume size: a sub-volume should span several feature lengths.

The autocorrelation is computed by FFT on the mean-subtracted region with
zero padding (no wrap-around), divided by the number of overlapping voxel
pairs at each shift and normalised by its value at zero shift.

    python scripts/autocorrelation_lengths.py --scans "data/real/VOI*/specimen*/*Scan1.dcm" \
        --extra data/porcine_vertebra/*unloaded*_voi.npy --side 128 --out output/autocorrelation

Writes results.json, results.csv and fig_autocorrelation.png.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def load(path):
    p = str(path)
    if p.lower().endswith(".npy"):
        return np.load(p)
    if p.lower().endswith(".dcm"):
        from trabecular.volume_io import read_dicom
        with open(p, "rb") as fh:
            return read_dicom([fh])
    from trabecular.benchmark import read_volume
    return read_volume(p)


def central_cube(v, side):
    sl = tuple(slice(max(0, (n - side) // 2), max(0, (n - side) // 2) + min(n, side)) for n in v.shape)
    return np.asarray(v[sl], np.float64)


def radial_autocorrelation(roi):
    """Direction-averaged normalised autocorrelation against shift (voxels)."""
    a = roi - roi.mean()
    shape = [2 * n for n in a.shape]
    ax = (0, 1, 2)
    F = np.fft.rfftn(a, shape, axes=ax)
    R = np.fft.irfftn(F * np.conj(F), shape, axes=ax)
    ones = np.fft.rfftn(np.ones_like(a), shape, axes=ax)
    N = np.fft.irfftn(ones * np.conj(ones), shape, axes=ax)
    R = np.fft.fftshift(R / np.maximum(np.rint(N), 1))
    R /= R[tuple(n // 2 for n in shape)]
    c = [np.arange(n) - n // 2 for n in shape]
    zz, yy, xx = np.meshgrid(*c, indexing="ij")
    r = np.floor(np.sqrt(zz ** 2 + yy ** 2 + xx ** 2)).astype(int)
    rmax = min(a.shape) // 2
    keep = r <= rmax
    sums = np.bincount(r[keep], weights=R[keep], minlength=rmax + 1)
    cnt = np.bincount(r[keep], minlength=rmax + 1)
    return sums / np.maximum(cnt, 1)


def crossing(curve, level):
    i = np.flatnonzero(curve < level)
    if not i.size:
        return None
    k = int(i[0])
    if k == 0:
        return 0.0
    y0, y1 = curve[k - 1], curve[k]
    return float(k - 1 + (y0 - level) / (y0 - y1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scans", nargs="*", default=[], help="globs of scans (DICOM, TIFF, NPY)")
    ap.add_argument("--extra", nargs="*", default=[], help="more scans, e.g. the porcine region")
    ap.add_argument("--side", type=int, default=128)
    ap.add_argument("--voxel-um", type=float, default=39.0)
    ap.add_argument("--equalise", action="store_true",
                    help="contrast-equalise first, as the DVC does (removes slow brightness trends)")
    ap.add_argument("--out", default=str(ROOT / "output" / "autocorrelation"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted({p for g in a.scans + a.extra for p in glob.glob(g)})
    rows, curves = [], {}
    for f in files:
        name = Path(f).stem
        vol = load(f)
        if a.equalise:
            from trabecular.dvc_workflow import equalise_contrast
            vol = equalise_contrast(central_cube(vol, a.side + 48))
        roi = central_cube(vol, a.side)
        c = radial_autocorrelation(roi)
        l1, l10 = crossing(c, 1 / np.e), crossing(c, 0.10)
        rows.append({"scan": name, "side": a.side, "equalised": a.equalise, "len_1e_vox": l1, "len_10pc_vox": l10,
                     "len_1e_um": l1 * a.voxel_um if l1 is not None else None,
                     "len_10pc_um": l10 * a.voxel_um if l10 is not None else None})
        curves[name] = c.tolist()
        print(rows[-1], flush=True)
    (out / "results.json").write_text(json.dumps({"rows": rows, "curves": curves}, indent=1))
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, c in curves.items():
        col = "#E0662E" if "544" in name or "porcine" in name else "#1D5C8C"
        ax.plot(np.arange(len(c)), c, color=col, lw=1, alpha=0.8)
    ax.axhline(1 / np.e, color="#64748B", ls="--", lw=0.8)
    ax.axhline(0.10, color="#64748B", ls=":", lw=0.8)
    ax.set_xlabel("shift (voxels)")
    ax.set_ylabel("normalised autocorrelation")
    ax.set_title("Grey-level autocorrelation of the bone scans (blue: vertebral VOIs; orange: porcine)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_autocorrelation.png", dpi=150)


if __name__ == "__main__":
    main()
