"""
Generate synthetic trabecular bone datasets as files, from the command line.

Same generator and settings as the Dimension reduction page, but written
straight to a folder, one file per sample, so the size is limited only by
disk and time. Each group is given as NAME:N:BVTV_LO-BVTV_HI:TBTH_LO-TBTH_HI
with optional :ANISO_LO-ANISO_HI and :PERFORATION.

Examples
--------
Two classes for a classifier, 100 cubes each:

    python scripts/make_dataset.py --out datasets/bvtv_classes --shape 64 \\
        --group low:100:0.20-0.28:140-180 --group high:100:0.36-0.45:190-230

Vertebral-like samples (anisotropy 2, perforation 0.3), with greyscale:

    python scripts/make_dataset.py --out datasets/vertebral --shape 96 --greyscale \\
        --group vertebral:50:0.38-0.44:195-220:2-2:0.3

Output: <out>/<group>/<group>_<index>_mask.nii.gz (and _greyscale),
<out>/dataset.csv, <out>/manifest.json. Re-running with the same arguments
gives the same volumes. Existing sample files are skipped, so an interrupted
run can be resumed.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trabecular import datasets as D  # noqa: E402


def parse_group(text: str) -> D.Group:
    parts = text.split(":")
    if len(parts) < 4:
        raise argparse.ArgumentTypeError(
            f"group {text!r}: expected NAME:N:BVTV_LO-BVTV_HI:TBTH_LO-TBTH_HI[:ANISO_LO-ANISO_HI[:PERF]]")

    def rng(s):
        lo, _, hi = s.partition("-")
        return (float(lo), float(hi or lo))
    g = D.Group(name=parts[0], n=int(parts[1]), bvtv=rng(parts[2]), tbth_um=rng(parts[3]))
    if len(parts) > 4:
        g.aniso = rng(parts[4])
    if len(parts) > 5:
        g.perforation = float(parts[5])
    return g


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--group", action="append", type=parse_group, required=True)
    ap.add_argument("--shape", type=int, nargs="+", default=[64],
                    help="cube side, or Z Y X (voxels)")
    ap.add_argument("--voxel-um", type=float, default=39.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sampling", choices=["random", "even"], default="random")
    ap.add_argument("--greyscale", action="store_true")
    ap.add_argument("--format", choices=["nifti", "tiff", "npy"], default="nifti")
    ap.add_argument("--no-measure", action="store_true", help="skip morphometrics (faster)")
    a = ap.parse_args(argv)

    shape = tuple(a.shape * 3) if len(a.shape) == 1 else tuple(a.shape)
    for g in a.group:
        g.sampling = a.sampling
    spec = D.DatasetSpec(groups=a.group, shape_zyx=shape, voxel_um=a.voxel_um, seed=a.seed,
                         greyscale=a.greyscale)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from trabecular.export import volume_bytes
    params = D.sample_parameters(spec)
    rows_path = out / "rows.jsonl"
    done = {}
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            r = json.loads(line)
            done[r["sample"]] = r
    t0 = time.time()
    for i, p in enumerate(params):
        sid = D.sample_id(p)
        if sid in done:
            continue
        s = D.generate_sample(p, shape, a.voxel_um, spec.close_iters, a.greyscale)
        if not a.no_measure:
            from trabecular.bridge import morphometric_features
            s["morphometrics"] = morphometric_features(s["mask"], a.voxel_um)
        gdir = out / p["group"]
        gdir.mkdir(exist_ok=True)
        ext, data = volume_bytes(s["mask"], a.voxel_um, a.format)
        (gdir / f"{sid}_mask{ext}").write_bytes(data)
        if s.get("greyscale") is not None:
            ext, data = volume_bytes(s["greyscale"], a.voxel_um, a.format)
            (gdir / f"{sid}_greyscale{ext}").write_bytes(data)
        header, rows = D.table([s])
        rec = dict(zip(header, rows[0]))
        with open(rows_path, "a") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
        done[sid] = rec
        print(f"[{len(done)}/{len(params)}] {sid}  BV/TV {s['bvtv']:.3f}  Tb.Th {s['tbth_um']:.0f} um  "
              f"({time.time() - t0:.0f} s)", flush=True)

    keys = []
    for r in done.values():
        keys += [k for k in r if k not in keys]
    with open(out / "dataset.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for p in params:
            w.writerow(done[D.sample_id(p)])
    (out / "manifest.json").write_text(json.dumps({"spec": spec.to_dict(), "format": a.format,
                                                   "n_samples": len(params)}, indent=1, default=float))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
