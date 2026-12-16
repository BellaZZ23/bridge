"""
Run time against volume size for the main steps of the platform, on one
machine: generation, morphometrics, voxel micro-FE (1% compression) and DVC
(block 32, step 16, rigid shift plus noise). With --tet, the tetrahedral
(scikit-fem) solver is timed too; --memory records the peak resident memory
of each step (needs psutil).

    python scripts/runtime_scaling.py --sides 64 96 128 --out output/runtime_scaling
    python scripts/runtime_scaling.py --sides 64 96 128 192 --tet --memory --out output/runtime_scaling_mem

Output: results.json and results.csv. Cores and CPU are recorded so that the
numbers can be compared with other machines.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "fe_coupling")]


def timed(fn):
    t = time.perf_counter()
    out = fn()
    return out, round(time.perf_counter() - t, 1)


def timed_mem(fn):
    """timed(), plus the peak resident memory (GB) of this process during fn, sampled every 0.1 s."""
    import threading
    import psutil
    proc, peak, stop = psutil.Process(), [0], threading.Event()

    def watch():
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            stop.wait(0.1)
    th = threading.Thread(target=watch, daemon=True)
    th.start()
    try:
        out, sec = timed(fn)
    finally:
        stop.set()
        th.join()
    peak[0] = max(peak[0], proc.memory_info().rss)
    return out, sec, round(peak[0] / 1e9, 2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sides", nargs="+", type=int, default=[64, 96, 128])
    ap.add_argument("--voxel-um", type=float, default=39.0)
    ap.add_argument("--no-fe", action="store_true")
    ap.add_argument("--tet", action="store_true", help="also time the tetrahedral solver")
    ap.add_argument("--max-tet-side", type=int, default=128, help="skip the tetrahedral solver above this side")
    ap.add_argument("--memory", action="store_true", help="record the peak memory of each step (psutil)")
    ap.add_argument("--out", default=str(ROOT / "output" / "runtime_scaling"))
    a = ap.parse_args(argv)
    from trabecular.fe.coupling import generate_bone_volume, run_fe_analysis
    from trabecular.generator_comparison import measure
    from trabecular.benchmark import run_dvc

    def step(r, key, fn):
        if a.memory:
            out, r[f"{key}_s"], r[f"{key}_peak_gb"] = timed_mem(fn)
        else:
            out, r[f"{key}_s"] = timed(fn)
        return out
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in a.sides:
        r = {"side": n, "voxels": n ** 3}
        vol = step(r, "generate", lambda: generate_bone_volume(
            nx=n, ny=n, nz=n, target_bvtv=0.35, seed=5, close_iters=1, aniso_ratio=2.0,
            perforation=0.15, smoothing=0.8, verbose=False, measure=False))
        m = np.asarray(vol["bone_mask"]).astype(np.uint8)
        step(r, "morphometrics", lambda: measure(m, a.voxel_um, fe=False))
        if not a.no_fe:
            step(r, "fe_voxel", lambda: run_fe_analysis(m, a.voxel_um / 1000, load_type="compression",
                                                        applied_strain=0.01, verbose=False))
            r["fe_elements"] = int(m.sum())
        if a.tet and n <= a.max_tet_side:
            from trabecular.fe.solver import run_techmesh_analysis
            step(r, "fe_tet", lambda: run_techmesh_analysis(m, a.voxel_um / 1000, load_type="compression",
                                                            applied_strain=0.01, verbose=False))
            r["fe_tet_elements"] = 6 * int(m.sum())
        rng = np.random.default_rng(0)
        ref = m.astype(np.float32) + rng.normal(0, 0.05, m.shape).astype(np.float32)
        defd = np.roll(m, 1, axis=0).astype(np.float32) + rng.normal(0, 0.05, m.shape).astype(np.float32)
        step(r, "dvc", lambda: run_dvc(ref, defd, block=32, step=16))
        rows.append(r)
        print(r, flush=True)
    meta = {"cpu": platform.processor() or platform.machine(), "cores": os.cpu_count(),
            "python": platform.python_version(), "rows": rows}
    (out / "results.json").write_text(json.dumps(meta, indent=1))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
