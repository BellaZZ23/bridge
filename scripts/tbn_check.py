"""
Cross-check of trabecular number (Tb.N) on the benchmark cubes.

BRIDGE reports Tb.N = 1 / (Tb.Th + Tb.Sp), the inverse of the mean distance
between the mid-axes of the structure when Tb.Th and Tb.Sp are the direct 3D
(sphere-fitting) thickness and separation. This script measures the distance
between mid-axes explicitly and compares the two, together with the older
plate-model value BV/TV / Tb.Th:

  mid-axes  = ridge of the Euclidean distance transform of the bone (voxels
              whose distance to marrow is a local maximum in a 3x3x3 window);
  spacing   = mean local thickness of the space between mid-axes plus the
              mean local thickness of the mid-axis set itself.

    python scripts/tbn_check.py --cubes output/generator_comparison/real_cubes.npy \
        --results output/generator_comparison --voxel-um 39

Writes tbn_check.json next to the results.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def midaxis_spacing_vox(mask) -> float:
    from trabecular.fe.measurements import local_thickness_map
    m = np.asarray(mask, bool)
    d = ndi.distance_transform_edt(m)
    ridge = m & (d >= ndi.maximum_filter(d, size=3) - 1e-6)
    gap = ~ridge
    return float(local_thickness_map(gap)[gap].mean() + local_thickness_map(ridge)[ridge].mean())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cubes", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--voxel-um", type=float, default=39.0)
    a = ap.parse_args(argv)
    cubes = np.load(a.cubes, mmap_mode="r")
    rows = {r["cube"]: r for f in glob.glob(str(Path(a.results) / "results_*.jsonl"))
            for r in map(json.loads, open(f)) if r["source"] == "real"}
    out = []
    for i in sorted(rows):
        r = rows[i]
        s = midaxis_spacing_vox(cubes[i])
        out.append({"cube": i, "TbN_midaxis_per_mm": 1000.0 / (s * a.voxel_um),
                    "TbN_per_mm": 1000.0 / (r["TbTh_um"] + r["TbSp_um"]),
                    "TbN_plate_per_mm": r["BVTV"] / (r["TbTh_um"] / 1000.0)})
        print(out[-1], flush=True)
    mid = np.array([o["TbN_midaxis_per_mm"] for o in out])
    thsp = np.array([o["TbN_per_mm"] for o in out])
    plate = np.array([o["TbN_plate_per_mm"] for o in out])
    summary = {"n": len(out),
               "midaxis_mean": float(mid.mean()), "thsp_mean": float(thsp.mean()), "plate_mean": float(plate.mean()),
               "thsp_vs_midaxis_mean_pct": float(np.mean((thsp - mid) / mid) * 100),
               "plate_vs_midaxis_mean_pct": float(np.mean((plate - mid) / mid) * 100),
               "corr_thsp_midaxis": float(np.corrcoef(thsp, mid)[0, 1]),
               "corr_plate_midaxis": float(np.corrcoef(plate, mid)[0, 1]),
               "rows": out}
    (Path(a.results) / "tbn_check.json").write_text(json.dumps(summary, indent=1))
    print({k: v for k, v in summary.items() if k != "rows"})


if __name__ == "__main__":
    main()
