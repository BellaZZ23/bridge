"""
Does twofold binning for micro-FE change the generator comparison? Re-solves
the axial apparent modulus at full resolution (39 um, no binning) for a
subset of the benchmark cubes and compares it with the stored binned value.

Every --every-th real cube is used, with the matched cubes of the chosen
generators rebuilt exactly as in the benchmark (stored scale, seed
10,000 + cube). Resumable: finished rows are kept.

    python scripts/benchmark_fullres.py --results output/generator_comparison_v3 \
        --methods ours_perf15 ours_aniso ours_perf voronoi_rods --every 4 --out output/benchmark_fullres

Writes results.jsonl and summary.json (mean full/binned ratio per source, and
the standardised difference from real bone at both resolutions).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def main(argv=None):
    from trabecular import generator_comparison as gc
    from compare_generators import load_real_cubes
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--methods", nargs="+", default=["ours_perf15", "ours_aniso", "ours_perf", "voronoi_rods"])
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--out", default=str(ROOT / "output" / "benchmark_fullres"))
    a = ap.parse_args(argv)
    res, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for p in sorted(res.glob("results_*.jsonl")) for l in open(p) if l.strip()]
    cubes = load_real_cubes(res)
    real = {r["cube"]: r for r in rows if r["source"] == "real"}
    pick = sorted(real)[::a.every]
    path = out / "results.jsonl"
    done = {(r["source"], r["cube"]) for r in map(json.loads, open(path))} if path.exists() else set()
    with open(path, "a") as fh:
        for i in pick:
            for src in ["real"] + a.methods:
                if (src, i) in done:
                    continue
                r = real[i] if src == "real" else next(q for q in rows if q["source"] == src and q["cube"] == i)
                m = cubes[i].astype(bool) if src == "real" else \
                    gc.generate(src, cubes[i].shape, real[i]["BVTV"], r["scale"], seed=10_000 + i)
                t = time.perf_counter()
                e_full = gc.apparent_modulus(m, axis=0)
                row = {"source": src, "cube": i, "BVTV": float(m.mean()), "E_z_rel_binned": r["E_z_rel"],
                       "E_z_rel_full": e_full, "ratio_full_over_binned": e_full / r["E_z_rel"] if r["E_z_rel"] else None,
                       "seconds": round(time.perf_counter() - t, 1)}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(row, flush=True)
    done_rows = [json.loads(l) for l in open(path)]
    summ = {"cubes": pick, "sources": {}}
    for src in ["real"] + a.methods:
        rr = [q for q in done_rows if q["source"] == src]
        if rr:
            summ["sources"][src] = {"n": len(rr),
                                    "E_binned_mean": float(np.mean([q["E_z_rel_binned"] for q in rr])),
                                    "E_full_mean": float(np.mean([q["E_z_rel_full"] for q in rr])),
                                    "ratio_mean": float(np.mean([q["ratio_full_over_binned"] for q in rr]))}
    if "real" in summ["sources"]:
        rb = [q for q in done_rows if q["source"] == "real"]
        for key in ("binned", "full"):
            vals = np.array([q[f"E_z_rel_{key}"] for q in rb])
            for src, s in summ["sources"].items():
                v = np.array([q[f"E_z_rel_{key}"] for q in done_rows if q["source"] == src])
                s[f"smd_{key}"] = float((v.mean() - vals.mean()) / vals.std(ddof=1)) if len(vals) > 1 else None
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
