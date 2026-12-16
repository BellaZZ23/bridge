"""
Export the masks for the BoneJ cross-check reported in the paper.

  * 10 real vertebral cubes from the generator benchmark (96^3 at 39 um), the
    lowest- and highest-BV/TV cube of each of the five specimens;
  * 2 synthetic cubes with the perforated preset, matched to two of those
    cubes exactly as in the benchmark (same scale and seed);
  * 2 phantoms with known answers: parallel plates 6 voxels thick every 16
    voxels, and a square lattice of rods of radius 3 voxels.

Each mask is written as an 8-bit ImageJ TIFF stack (bone 255, marrow 0) with
the voxel size (0.039 mm) in its metadata, and BRIDGE's values for the same
masks go to expected.csv (BV/TV, Tb.Th, Tb.Sp, Conn.D, DA, SMI).

    python validation/bonej_comparison/export_paper_set.py \
        --results output/generator_comparison --out validation/bonej_comparison/paper_set
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

KEYS = ("BVTV", "TbTh_um", "TbSp_um", "ConnD_per_mm3", "DA", "SMI")


def load_cubes(folder: Path):
    z = np.load(folder / "real_cubes_packed.npz")
    shape = tuple(int(s) for s in z["shape"])
    return np.unpackbits(z["bits"])[: int(np.prod(shape))].reshape(shape).astype(bool)


def write_tiff(path, mask, voxel_mm):
    import tifffile
    tifffile.imwrite(str(path), (mask.astype(np.uint8) * 255), imagej=True,
                     resolution=(1.0 / voxel_mm, 1.0 / voxel_mm),
                     metadata={"spacing": voxel_mm, "unit": "mm", "axes": "ZYX"})


def main(argv=None):
    from trabecular import generator_comparison as gc
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default=str(ROOT / "validation" / "bonej_comparison" / "paper_set"))
    ap.add_argument("--voxel-um", type=float, default=39.0)
    a = ap.parse_args(argv)
    res = Path(a.results)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(res / "real_cubes.json"))["cubes"]
    rows = [json.loads(l) for f in sorted(glob.glob(str(res / "results_*.jsonl"))) for l in open(f)]
    real = {r["cube"]: r for r in rows if r["source"] == "real"}
    syn = {r["cube"]: r for r in rows if r["source"] == "ours_perf15"}
    cubes = load_cubes(res)
    by_spec = defaultdict(list)
    for i, c in enumerate(meta):
        by_spec[c["specimen"]].append((real[i]["BVTV"], i))
    chosen = []
    for s in sorted(by_spec):
        v = sorted(by_spec[s])
        chosen += [v[0][1], v[-1][1]] if len(v) > 1 else [v[0][1]]
    table = []
    for i in chosen:
        name = f"real_specimen{meta[i]['specimen']}_cube{i:02d}"
        write_tiff(out / f"{name}.tif", cubes[i], a.voxel_um / 1000)
        table.append({"name": name, "kind": "real", "cube": i, **{k: real[i][k] for k in KEYS}})
    for i in chosen[:2]:
        r = syn[i]
        m = gc.generate("ours_perf15", cubes[i].shape, real[i]["BVTV"], r["scale"], seed=10_000 + i)
        name = f"synthetic_perforated_cube{i:02d}"
        write_tiff(out / f"{name}.tif", m, a.voxel_um / 1000)
        mm = gc.measure(m, a.voxel_um, fe=False)
        table.append({"name": name, "kind": "synthetic", "cube": i, **{k: mm[k] for k in KEYS}})
    n = 96
    plates = np.zeros((n, n, n), bool)
    for x0 in range(5, n, 16):
        plates[:, :, x0:x0 + 6] = True
    rods = np.zeros((n, n, n), bool)
    zz, yy = np.mgrid[0:n, 0:n]
    for y0 in range(8, n, 16):
        for z0 in range(8, n, 16):
            rods[(zz - z0) ** 2 + (yy - y0) ** 2 <= 9, :] = True
    for name, m in (("phantom_plates_t6_p16", plates), ("phantom_rods_r3_p16", rods)):
        write_tiff(out / f"{name}.tif", m, a.voxel_um / 1000)
        mm = gc.measure(m, a.voxel_um, fe=False)
        table.append({"name": name, "kind": "phantom", "cube": "", **{k: mm[k] for k in KEYS}})
    with open(out / "expected.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["name", "kind", "cube", *KEYS])
        w.writeheader()
        for t in table:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items()})
    with open(out / "bonej_template.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "BVTV", "TbTh_um", "TbSp_um", "ConnD_per_mm3", "DA", "SMI"])
        for t in table:
            w.writerow([t["name"], "", "", "", "", "", ""])
    print(f"{len(table)} masks written to {out}")


if __name__ == "__main__":
    main()
