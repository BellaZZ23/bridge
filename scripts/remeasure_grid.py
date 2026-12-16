"""
Re-measure Tb.Th, Tb.Sp, DA and the edge-corrected Conn.D of the anisotropy x
perforation grid with the current (BoneJ-consistent) code, keeping the stored
FE moduli.

Each cell is rebuilt with its stored scale and seed; a cell whose BV/TV does
not reproduce is left unchanged and flagged. The real-bone reference means
are taken from the re-measured benchmark.

    python scripts/remeasure_grid.py --grid output/aniso_perforation_grid \
        --results output/generator_comparison_v2
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main(argv=None):
    from trabecular import generator_comparison as gc
    from trabecular.fe.measurements import local_thickness_map
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--side", type=int, default=96)
    ap.add_argument("--voxel-um", type=float, default=39.0)
    a = ap.parse_args(argv)
    g = Path(a.grid)
    if not (g / "results_before_fix.json").exists():
        shutil.copy(g / "results.json", g / "results_before_fix.json")
    old = json.loads((g / "results_before_fix.json").read_text())
    real = [r for f in glob.glob(str(Path(a.results) / "results_*.jsonl")) for r in map(json.loads, open(f))
            if r["source"] == "real"]
    ref = {k: (float(np.mean([r[k] for r in real])), float(np.std([r[k] for r in real])))
           for k in old["real"] if k in real[0]}
    rows = []
    for r in old["rows"]:
        m = gc._ours((a.side,) * 3, old["real"]["BVTV"][0], r["scale"], r["seed"], close_iters=1,
                     aniso_ratio=r["aniso"], perforation=r["perforation"], smoothing=0.8)
        new = dict(r)
        if abs(float(m.mean()) - r["BVTV"]) > 1e-4:
            new["remeasured"] = False
            print("BV/TV not reproduced:", r["aniso"], r["perforation"], r["seed"], m.mean(), r["BVTV"])
        else:
            tb = float(local_thickness_map(m)[m].mean() * a.voxel_um)
            sp = float(local_thickness_map(~m)[~m].mean() * a.voxel_um)
            da = gc.mil_anisotropy(m)[0]
            from trabecular.fe.measurements import euler_delta
            tv_mm3 = m.size * (a.voxel_um / 1000.0) ** 3
            new.update(TbTh_um_v1=r["TbTh_um"], TbSp_um_v1=r["TbSp_um"], DA_fabric=r["DA"],
                       ConnD_raw_per_mm3=r["ConnD_per_mm3"],
                       ConnD_per_mm3=float((1.0 - euler_delta(m)) / tv_mm3),
                       TbTh_um=tb, TbSp_um=sp, DA=da, remeasured=True)
        rows.append(new)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in new.items()}, flush=True)
    (g / "results.json").write_text(json.dumps({"real": ref, "rows": rows}, indent=1))
    with open(g / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    replot(g, ref, rows)
    print(f"written to {g}")


def replot(g, ref, rows):
    """Redraw fig_aniso_perforation_grid.png from slices.npz with the new values."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paper_style import apply, panel
    apply()
    sl = np.load(g / "slices.npz")
    an_ = sorted({r["aniso"] for r in rows})
    pf_ = sorted({r["perforation"] for r in rows})
    fig, ax = plt.subplots(len(pf_), len(an_), figsize=(2.6 * len(an_), 3.25 * len(pf_)))
    for i, p in enumerate(pf_):
        for j, an in enumerate(an_):
            rr = [r for r in rows if r["aniso"] == an and r["perforation"] == p]
            ax[i, j].imshow(sl[f"a{an}_p{p}"], cmap="gray", interpolation="nearest")
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            ax[i, j].set_xlabel(f"Conn.D {np.mean([r['ConnD_per_mm3'] for r in rr]):.1f} mm⁻³ · "
                                f"E/E₀ {np.mean([r['E_z_rel'] for r in rr]):.3f}\n"
                                f"DA {np.mean([r['DA'] for r in rr]):.2f}", fontsize=10)
            if i == 0:
                ax[i, j].set_title(f"anisotropy a = {an:g}", fontsize=12, fontweight="bold")
            if j == 0:
                ax[i, j].set_ylabel(f"perforation p = {p:g}", fontsize=12, fontweight="bold")
    tb = np.mean([r["TbTh_um"] for r in rows])
    fig.tight_layout(rect=(0, 0, 1, 1), h_pad=1.6)
    fig.savefig(g / "fig_aniso_perforation_grid.png")


if __name__ == "__main__":
    main()
