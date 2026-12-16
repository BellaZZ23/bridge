"""
How apparent modulus scales with bone volume fraction, for real bone and
each generator in the benchmark: fits E = a (BV/TV)^k to the axial (E_z) and
transverse (E_x) moduli of the matched cubes, with bootstrap 95% intervals,
and the gain in explained variance when DA is added as a second predictor
(log E = c0 + k log BV/TV + c1 log(1/(1 - DA))). For comparison, Zysset
(2003, J Biomech 36:1469) reports k from 1 to 3 for human trabecular bone.

    python scripts/modulus_scaling.py --results output/generator_comparison

Reads results_*.jsonl written by compare_generators.py run; writes
modulus_scaling.json next to them.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np


def r2(X, y):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum(), b


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="folder with results_*.jsonl")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(argv)
    rows = [json.loads(l) for f in sorted(glob.glob(str(Path(a.results) / "results_*.jsonl"))) for l in open(f)]
    by = {}
    for r in rows:
        by.setdefault(r["source"], []).append(r)
    rng = np.random.default_rng(0)
    out = {}
    for src, rr in sorted(by.items()):
        res = {"n": len(rr)}
        for key, name in (("E_z_rel", "axial"), ("E_x_rel", "transverse")):
            rr2 = [r for r in rr if r.get(key, 0) > 0 and r["BVTV"] > 0 and r["DA"] < 1]
            x = np.log([r["BVTV"] for r in rr2])
            y = np.log([r[key] for r in rr2])
            d = np.log([1 / (1 - r["DA"]) for r in rr2])
            k = float(np.polyfit(x, y, 1)[0])
            boot = []
            for _ in range(a.boot):
                i = rng.integers(0, len(x), len(x))
                boot.append(np.polyfit(x[i], y[i], 1)[0])
            r2_bv, _ = r2(np.c_[np.ones_like(x), x], y)
            r2_da, _ = r2(np.c_[np.ones_like(x), x, d], y)
            res[name] = {"k": k, "k_lo": float(np.percentile(boot, 2.5)), "k_hi": float(np.percentile(boot, 97.5)),
                         "r2_bvtv": float(r2_bv), "r2_bvtv_da": float(r2_da)}
        out[src] = res
        ax, tr = res["axial"], res["transverse"]
        print(f"{src:16s} axial k {ax['k']:.2f} [{ax['k_lo']:.2f}, {ax['k_hi']:.2f}] r2 {ax['r2_bvtv']:.2f}->{ax['r2_bvtv_da']:.2f}   "
              f"transverse k {tr['k']:.2f} [{tr['k_lo']:.2f}, {tr['k_hi']:.2f}]")
    (Path(a.results) / "modulus_scaling.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
