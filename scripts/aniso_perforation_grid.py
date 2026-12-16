"""
Effect of the generator's two architecture controls, anisotropy ratio a and
perforation p, on the structure and stiffness of matched synthetic bone.

For each (a, p) on a grid, volumes are generated at the mean BV/TV and Tb.Th
of the 44 real vertebral cubes of the benchmark (one closing pass, smoothing
0.8), and measured exactly as in the benchmark (trabecular.generator_comparison
.measure: Conn.D, DA, Tb.Sp and the axial and transverse micro-FE moduli on
the mask binned twofold). The figure shows one axial slice per cell with
Conn.D and the axial modulus beneath it, against the real-bone means.

    python scripts/aniso_perforation_grid.py --results output/generator_comparison \
        --aniso 1 1.5 2 3 --perforation 0 0.15 0.3 --seeds 1 2 --out output/aniso_perforation_grid

Writes results.json, results.csv and fig_aniso_perforation_grid.png.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def generate(shape, bvtv, tbth_um, voxel_um, aniso, perf, seed, iters=4, tol_um=8.0):
    from trabecular import generator_comparison as gc
    from trabecular.fe.measurements import local_thickness_map
    scale = max(0.8, 0.45 * tbth_um / voxel_um)
    best = None
    for _ in range(iters):
        m = gc._ours(shape, bvtv, scale, seed, close_iters=1, aniso_ratio=aniso,
                     perforation=perf, smoothing=0.8)
        th = float(local_thickness_map(m)[m].mean() * voxel_um) if m.any() else 0.0
        if best is None or abs(th - tbth_um) < abs(best[1] - tbth_um):
            best = (m, th, scale)
        if abs(th - tbth_um) <= tol_um or th <= 0:
            break
        scale = float(np.clip(scale * tbth_um / th, 0.5, 12.0))
    return best


def main(argv=None):
    from trabecular import generator_comparison as gc
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="benchmark folder with results_*.jsonl (real-bone targets)")
    ap.add_argument("--aniso", nargs="+", type=float, default=[1.0, 1.5, 2.0, 3.0])
    ap.add_argument("--perforation", nargs="+", type=float, default=[0.0, 0.15, 0.3])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--side", type=int, default=96)
    ap.add_argument("--voxel-um", type=float, default=39.0)
    ap.add_argument("--out", default=str(ROOT / "output" / "aniso_perforation_grid"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    real = [r for f in glob.glob(str(Path(a.results) / "results_*.jsonl")) for r in map(json.loads, open(f))
            if r["source"] == "real"]
    keys = ("BVTV", "TbTh_um", "TbSp_um", "ConnD_per_mm3", "DA", "E_z_rel", "E_x_rel", "E_ratio", "SMI")
    ref = {k: (float(np.mean([r[k] for r in real])), float(np.std([r[k] for r in real]))) for k in keys if k in real[0]}
    rows, slices = [], {}
    prev = out / "results.json"
    if prev.exists():                 # resume: keep finished cells
        rows = json.loads(prev.read_text())["rows"]
    done = {(r["aniso"], r["perforation"], r["seed"]) for r in rows}
    for an in a.aniso:
        for p in a.perforation:
            for s in a.seeds:
                m, th, scale = generate((a.side,) * 3, ref["BVTV"][0], ref["TbTh_um"][0], a.voxel_um, an, p, s)
                if (an, p, s) in done:
                    if s == a.seeds[0]:
                        slices[(an, p)] = m[:, a.side // 2, :]
                    continue
                r = gc.measure(m, a.voxel_um, fe=True, fe_bin=2)
                row = {"aniso": an, "perforation": p, "seed": s, "scale": scale,
                       **{k: float(r[k]) for k in keys if k in r}}
                rows.append(row)
                if s == a.seeds[0]:
                    slices[(an, p)] = m[:, a.side // 2, :]
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
                (out / "results.json").write_text(json.dumps({"real": ref, "rows": rows}, indent=1))
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(out / "slices.npz", **{f"a{an}_p{p}": v for (an, p), v in slices.items()})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paper_style import apply, panel
    apply()
    na, npf = len(a.aniso), len(a.perforation)
    fig, ax = plt.subplots(npf, na, figsize=(2.6 * na, 2.95 * npf))
    for i, p in enumerate(a.perforation):
        for j, an in enumerate(a.aniso):
            rr = [r for r in rows if r["aniso"] == an and r["perforation"] == p]
            cd = np.mean([r["ConnD_per_mm3"] for r in rr])
            ez = np.mean([r["E_z_rel"] for r in rr])
            ax[i, j].imshow(slices[(an, p)], cmap="gray", interpolation="nearest")
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            ax[i, j].set_xlabel(f"Conn.D {cd:.1f} mm⁻³ · E/E₀ {ez:.3f}", fontsize=10)
            if i == 0:
                ax[i, j].set_title(f"anisotropy a = {an:g}", fontsize=12, fontweight="bold")
            if j == 0:
                ax[i, j].set_ylabel(f"perforation p = {p:g}", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 1))
    fig.savefig(out / "fig_aniso_perforation_grid.png")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
