"""
Does the generator's remaining BS/BV gap come from how the real cubes were imaged?

The real cubes were segmented from smoothed micro-CT greyscale, the synthetic
cubes are compared as clean binary masks. This script passes synthetic cubes
(matched to real cubes by scripts/compare_generators.py) through simulated
micro-CT greyscale, Gaussian smoothing and re-segmentation at the threshold
that keeps BV/TV, and compares the architecture before and after.

    python scripts/generator_imaging_check.py --method ours_perf15 --sigma 1.0

Needs the results of compare_generators.py (results_*.jsonl) in --out.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "fe_coupling")]

KEYS = ("BVTV", "TbTh_um", "TbSp_um", "BSBV_per_mm", "ConnD_per_mm3", "SMI")


def main(argv=None):
    from scipy.ndimage import gaussian_filter
    import trabecular.generator_comparison as gc
    from trabecular.fe.coupling import generate_grayscale
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "output" / "generator_comparison"))
    ap.add_argument("--method", default="ours_perf15")
    ap.add_argument("--sigma", type=float, default=1.0, help="smoothing before segmentation (voxels)")
    ap.add_argument("--every", type=int, default=4, help="use every n-th real cube")
    a = ap.parse_args(argv)
    out = Path(a.out)
    rows = [json.loads(l) for p in sorted(out.glob("results_*.jsonl")) for l in open(p)]
    real = {r["cube"]: r for r in rows if r["source"] == "real"}
    syn = {r["cube"]: r for r in rows if r["source"] == a.method}
    sd = {k: float(np.std([r[k] for r in real.values()])) for k in KEYS}
    cubes = [c for c in sorted(real)[::a.every] if c in syn]
    res = {"direct": [], "imaged": []}
    for c in cubes:
        t = real[c]
        m = gc.generate(a.method, (t.get("cube_size", 96),) * 3, t["BVTV"], syn[c]["scale"], seed=10_000 + c)
        g = gaussian_filter(generate_grayscale(m.astype(np.uint8), seed=c).astype(np.float32), a.sigma)
        mi = g > np.quantile(g, 1 - m.mean())
        for name, mask in (("direct", m), ("imaged", mi)):
            r = gc.measure(mask.astype(bool), 39.0, fe=False)
            res[name].append({k: float(r[k]) for k in KEYS})
        print(f"cube {c}", flush=True)
    summary = {"method": a.method, "sigma": a.sigma, "cubes": cubes, "real": {}, "direct": {}, "imaged": {}}
    for k in KEYS:
        rm = float(np.mean([real[c][k] for c in cubes]))
        summary["real"][k] = rm
        for name in ("direct", "imaged"):
            v = float(np.mean([r[k] for r in res[name]]))
            summary[name][k] = {"mean": v, "smd": (v - rm) / sd[k] if sd[k] else None}
    (out / f"imaging_check_{a.method}.json").write_text(json.dumps(summary, indent=1))
    for name in ("direct", "imaged"):
        print(f"{name:7s}", "  ".join(f"{k} {summary[name][k]['mean']:.3f} ({summary[name][k]['smd']:+.2f})" for k in KEYS))
    print("real   ", "  ".join(f"{k} {summary['real'][k]:.3f}" for k in KEYS))


if __name__ == "__main__":
    main()
