"""
Mesh-resolution study: how the apparent modulus of micro-FE changes when the
bone mask is binned (sub-sampled) by 2 and 4 before meshing.

Generated volumes with the perforated vertebral preset (anisotropy 2, one
closing pass, perforation 0.15, smoothing 0.8), matched to a target Tb.Th,
for several BV/TV and seeds. For each, the axial apparent modulus (relative
to the tissue modulus) is solved at full resolution and after binning
twofold and fourfold (majority vote of 2x2x2 voxels), and the error relative
to full resolution is reported with the number of elements across a mean
trabecula (Tb.Th / element size).

    python scripts/mesh_resolution.py --bvtv 0.20 0.27 0.33 0.41 --seeds 1 2 \
        --side 96 --voxel-um 39 --tbth-um 210 --out output/mesh_resolution

Writes results.json, results.csv and fig_mesh_resolution.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def matched_volume(shape, bvtv, tbth_um, voxel_um, seed, iters=4, tol_um=8.0):
    from trabecular import generator_comparison as gc
    from trabecular.fe.measurements import local_thickness_map
    scale = max(0.8, 0.45 * tbth_um / voxel_um)
    best = None
    for _ in range(iters):
        m = gc._ours(shape, bvtv, scale, seed, close_iters=1, aniso_ratio=2.0,
                     perforation=0.15, smoothing=0.8)
        th = float(local_thickness_map(m)[m].mean() * voxel_um) if m.any() else 0.0
        if best is None or abs(th - tbth_um) < abs(best[2] - tbth_um):
            best = (m, scale, th)
        if abs(th - tbth_um) <= tol_um or th <= 0:
            break
        scale = float(np.clip(scale * tbth_um / th, 0.5, 12.0))
    return best


def main(argv=None):
    from trabecular import generator_comparison as gc
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bvtv", nargs="+", type=float, default=[0.20, 0.27, 0.33, 0.41])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--side", type=int, default=96)
    ap.add_argument("--voxel-um", type=float, default=39.0)
    ap.add_argument("--tbth-um", type=float, default=210.0)
    ap.add_argument("--bins", nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--out", default=str(ROOT / "output" / "mesh_resolution"))
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from results.json without new runs")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    prev = out / "results.json"
    if prev.exists():                 # resume: keep finished volumes
        rows = json.loads(prev.read_text())
    done = {(r["bvtv_target"], r["seed"]) for r in rows if r["bin"] == max(a.bins)}
    rows = [r for r in rows if (r["bvtv_target"], r["seed"]) in done]
    for bv in a.bvtv:
        for seed in a.seeds:
            if (bv, seed) in done or a.plot_only:
                continue
            m, scale, th = matched_volume((a.side,) * 3, bv, a.tbth_um, a.voxel_um, seed)
            ref = None
            for b in a.bins:
                mb = m
                for _ in range(int(np.log2(b))):
                    mb = gc._bin2(mb)
                t0 = time.perf_counter()
                e = gc.apparent_modulus(mb, axis=0)
                secs = time.perf_counter() - t0
                ref = e if b == 1 else ref
                r = {"bvtv_target": bv, "seed": seed, "bvtv": float(m.mean()), "tbth_um": th,
                     "bin": b, "voxel_um_fe": a.voxel_um * b, "elements_across": th / (a.voxel_um * b),
                     "bvtv_binned": float(mb.mean()), "E_z_rel": float(e),
                     "error_pct": float((e - ref) / ref * 100) if ref else 0.0, "seconds": round(secs, 1)}
                rows.append(r)
                print(r, flush=True)
                (out / "results.json").write_text(json.dumps(rows, indent=1))
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paper_style import apply, panel
    apply()
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
    cols = plt.cm.viridis(np.linspace(0.1, 0.85, len(a.bvtv)))
    for c, bv in zip(cols, a.bvtv):
        rr = [r for r in rows if r["bvtv_target"] == bv]
        xs = [np.mean([r["elements_across"] for r in rr if r["bin"] == b]) for b in a.bins]
        ys = [np.mean([r["error_pct"] for r in rr if r["bin"] == b]) for b in a.bins]
        ax[0].plot(a.bins, [np.mean([r["E_z_rel"] for r in rr if r["bin"] == b]) for b in a.bins], "o-", color=c, label=f"BV/TV {bv:.2f}")
        ax[1].plot(xs, ys, "o-", color=c, label=f"BV/TV {bv:.2f}")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xticks(a.bins, [f"{b}× ({a.voxel_um * b:.0f} µm)" for b in a.bins])
    ax[0].set_xlabel("binning before meshing (element size)")
    ax[0].set_ylabel("axial apparent modulus / tissue modulus")
    ax[0].legend()
    ax[1].axhline(0, color="#94A3B8", lw=0.8)
    ax[1].axvspan(3, 4, color="#E2E8F0", label="3–4 elements (Bouxsein et al.)")
    ax[1].set_xlabel("elements across a mean trabecula (Tb.Th / element size)")
    ax[1].set_ylabel("modulus error against full resolution (%)")
    ax[1].legend(loc="upper right")
    panel(ax[0], "a", x=-0.18); panel(ax[1], "b", x=-0.18)
    fig.tight_layout(w_pad=3)
    fig.savefig(out / "fig_mesh_resolution.png")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
