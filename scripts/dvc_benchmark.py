"""
Benchmark the DVC module on a pair of scans and compare with other DVC codes.

Example (DVC Challenge-style data, other code's results as a CSV):

    python scripts/dvc_benchmark.py --ref foam_ref.tif --def foam_def.tif \\
        --voxel-um 20 --block 32 --step 16 \\
        --compare other_code.csv --label "Other code" --other-units um \\
        --out results/foam

Raw files need --shape Z Y X and --dtype (for example uint16). Use --crop
z0:z1,y0:y1,x0:x1 to work on part of a large scan. If the imposed deformation
is known, give --translation DZ DY DX (voxels) and/or --strain AXIS VALUE to
get errors against it.

Writes summary.json, summary.csv, ours_points.csv and distributions.png to --out.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                                                  # noqa: E402
from trabecular.benchmark import (                                  # noqa: E402
    benchmark, load_points, parse_crop, read_volume, run_dvc, write_report,
)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="reference scan")
    ap.add_argument("--def", dest="defd", required=True, help="deformed scan")
    ap.add_argument("--mask", help="optional mask (same shape); blocks under 25%% mask are skipped")
    ap.add_argument("--shape", nargs=3, type=int, metavar=("Z", "Y", "X"), help="for raw files")
    ap.add_argument("--dtype", help="for raw files, e.g. uint8, uint16, float32")
    ap.add_argument("--big-endian", action="store_true", help="raw file byte order")
    ap.add_argument("--offset", type=int, default=0, help="raw file header bytes to skip")
    ap.add_argument("--key", help="variable name inside .mat/.h5 files")
    ap.add_argument("--crop", help="z0:z1,y0:y1,x0:x1")
    ap.add_argument("--block", type=int, default=24)
    ap.add_argument("--step", type=int, default=12)
    ap.add_argument("--voxel-um", type=float, default=None)
    ap.add_argument("--no-refine", action="store_true",
                    help="skip the sub-voxel Gauss-Newton refinement (faster, less accurate)")
    ap.add_argument("--compare", action="append", default=[], help="other code's result table (repeatable)")
    ap.add_argument("--label", action="append", default=[], help="name for each --compare")
    ap.add_argument("--other-units", choices=["voxel", "um", "mm"], default="voxel",
                    help="units of positions and displacements in --compare files")
    ap.add_argument("--translation", nargs=3, type=float, metavar=("DZ", "DY", "DX"))
    ap.add_argument("--strain", nargs=2, action="append", metavar=("AXIS", "VALUE"),
                    help="known uniform strain along axis 0=z, 1=y, 2=x (repeatable)")
    ap.add_argument("--origin", nargs=3, type=float, metavar=("Z", "Y", "X"),
                    help="point that does not move under --strain (default: 0,0,0 of the crop)")
    ap.add_argument("--out", default="results/dvc_benchmark")
    a = ap.parse_args(argv)

    kw = dict(shape=a.shape, dtype=a.dtype, byteorder=">" if a.big_endian else "<",
              offset=a.offset, key=a.key)
    crop = parse_crop(a.crop)
    ref = np.asarray(read_volume(a.ref, **kw)[crop], dtype=np.float32)
    defd = np.asarray(read_volume(a.defd, **kw)[crop], dtype=np.float32)
    mask = np.asarray(read_volume(a.mask, **kw)[crop]) > 0 if a.mask else None
    if ref.shape != defd.shape:
        sys.exit(f"reference {ref.shape} and deformed {defd.shape} differ in shape")
    print(f"volumes {ref.shape}, block {a.block}, step {a.step}")

    t = time.time()
    res = run_dvc(ref, defd, block=a.block, step=a.step, mask=mask, refine=not a.no_refine)
    print(f"DVC: {int(np.isfinite(res.u).all(axis=0).sum())} of {res.u[0].size} blocks matched in {time.time() - t:.0f} s")

    scale = {"voxel": 1.0, "um": a.voxel_um or 1.0, "mm": (a.voxel_um or 1.0) / 1000.0}[a.other_units]
    if a.other_units != "voxel" and not a.voxel_um:
        sys.exit("--other-units um/mm needs --voxel-um")
    others = {}
    for i, path in enumerate(a.compare):
        label = a.label[i] if i < len(a.label) else Path(path).stem
        others[label] = load_points(path, scale=scale)
        if crop[0].start or crop[1].start or crop[2].start:
            for c, s in zip("zyx", crop):
                others[label][c] = others[label][c] - (s.start or 0)

    strain = {int(ax): float(v) for ax, v in (a.strain or [])}
    report = benchmark(res, others, voxel_um=a.voxel_um, translation=a.translation,
                       strain=strain or None, origin=a.origin)
    written = write_report(report, res, a.out, others)

    if report["truth"]:
        tr = report["truth"]
        print(f"against the imposed deformation: RMSE {tr['rmse_vox']:.3f} voxels, max {tr['max_err_vox']:.3f}")
    for label, e in report["others"].items():
        pw = e.get("pointwise") or {}
        w = {c: e["displacement"][c]["compare"].get("wasserstein") for c in ("uz", "uy", "ux")}
        print(f"vs {label}: point-by-point RMS difference {pw.get('rms_diff_vox', float('nan')):.3f} voxels; "
              f"Wasserstein uz/uy/ux {w['uz']:.3f}/{w['uy']:.3f}/{w['ux']:.3f} voxels")
    print("written:", ", ".join(str(p) for p in written))


if __name__ == "__main__":
    main()
