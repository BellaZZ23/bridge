"""
Re-measure the paper set with the current BRIDGE code, from the TIFF masks.

Run after a change to the morphometrics (for example the November 2026
BoneJ-consistent local thickness and DA). The previous expected.csv is kept
as expected_before_fix.csv, so the comparison can be shown both ways:

    python validation/bonej_comparison/remeasure_paper_set.py --set validation/bonej_comparison/paper_set
    python validation/bonej_comparison/compare_paper_set.py   --set validation/bonej_comparison/paper_set
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from trabecular import generator_comparison as gc  # noqa: E402

KEYS = ("BVTV", "TbTh_um", "TbSp_um", "ConnD_per_mm3", "DA", "SMI")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True)
    ap.add_argument("--voxel-um", type=float, default=39.0)
    a = ap.parse_args(argv)
    d = Path(a.set)
    old = d / "expected.csv"
    keep = d / "expected_before_fix.csv"
    if old.exists() and not keep.exists():
        shutil.copy(old, keep)
    with open(keep if keep.exists() else old) as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        m = tifffile.imread(d / f"{r['name']}.tif") > 0
        mm = gc.measure(m, a.voxel_um, fe=False)
        new = {"name": r["name"], "kind": r["kind"], "cube": r["cube"]}
        new.update({k: round(float(mm[k]), 4) for k in KEYS})
        new["DA_fabric"] = round(float(mm["DA_fabric"]), 4)
        out.append(new)
        print(new, flush=True)
    with open(old, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"written {old} (previous values in {keep.name})")


if __name__ == "__main__":
    main()
