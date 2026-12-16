"""
Side-by-side comparison of the BRIDGE DVC with spam's local DVC
(spam.DIC.ldic; Stamati et al., 2020) on the same images: accuracy against
an imposed deformation and run time.

For each imposed field (sub-voxel shift, general shift, 1% compression along
Z, 1% tension along X) the scan is deformed, independent noise is added to
both copies, and both copies are optionally contrast-equalised, exactly as in
scripts/dvc_known_deformation.py. Both codes then correlate the SAME pair of
images on a regular grid of nodes (step 12 voxels) with cubic windows of 24
voxels (BRIDGE) and 25 voxels (spam, half-window 12). Errors are scored
against the imposed field at nodes whose window lies at least 90% inside the
material. spam runs with its default affine shape function and linear
interpolation, from a zero initial guess; BRIDGE with phase correlation and
Gauss-Newton refinement. Times are wall-clock on the same machine; the number
of spam processes is reported.

    python scripts/spam_comparison.py --scan dvc-data/tiff_files/Neutron_Concrete_bin8.tif \
        --voxel-um 97 --cylinder 80 16 --z 12:176 --equalise --out output/dvc_validation/spam_comparison

spam needs gmsh for its mesh module only; if gmsh cannot load, put a dummy
gmsh.py on PYTHONPATH. Writes results.json, results.csv and fig_spam_comparison.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from trabecular import dvc_workflow as W  # noqa: E402
from trabecular.benchmark import read_volume, run_dvc, strain_from_grid  # noqa: E402
from dvc_known_deformation import block_fraction, material_mask  # noqa: E402


def score(u_grid, axes, ok, u_true_fn, step, block, mask):
    """Displacement and strain errors on a node grid (3, nz, ny, nx)."""
    frac = block_fraction(mask, axes, block)
    use = ok & (frac >= 0.9) & np.all(np.isfinite(u_grid), axis=0)
    g = np.meshgrid(*axes, indexing="ij")
    pts = np.stack([a.ravel() for a in g], axis=1)
    true = u_true_fn(pts).T.reshape(u_grid.shape)
    err = (u_grid - true)[:, use]
    out = {"nodes_scored": int(use.sum()),
           "rmse_vox": float(np.sqrt(np.mean(np.sum(err ** 2, axis=0)))) if use.any() else None}
    for d, n in enumerate("zyx"):
        out[f"bias_u{n}_vox"] = float(err[d].mean()) if use.any() else None
        out[f"sd_u{n}_vox"] = float(err[d].std()) if use.any() else None
    inner = use.copy()
    for d in range(3):
        for sh in (1, -1):
            nb = np.roll(use, sh, axis=d)
            edge = [slice(None)] * 3
            edge[d] = slice(0, 1) if sh == 1 else slice(-1, None)
            nb[tuple(edge)] = False
            inner &= nb
    e = strain_from_grid(np.where(np.isfinite(u_grid), u_grid, np.nan), step)
    et = strain_from_grid(true, step)
    for c in ("ezz", "exx"):
        if inner.any():
            de = (e[c] - et[c])[inner]
            de = de[np.isfinite(de)]
            out[f"measured_{c}"] = float(np.nanmean(e[c][inner]))
            out[f"true_{c}"] = float(np.mean(et[c][inner]))
            out[f"sd_{c}"] = float(de.std()) if de.size else None
    return out


def run_spam(a, b, step, hws, processes):
    import spam.DIC as D
    nodes, dims = D.makeGrid(a.shape, step)
    t0 = time.perf_counter()
    phi, rs, *_ = D.ldic(a, b, nodes, np.array([hws] * 3), processes=processes)
    secs = time.perf_counter() - t0
    u = phi[:, :3, 3].T.reshape((3,) + tuple(int(x) for x in dims))
    ok = (rs == 2).reshape(tuple(int(x) for x in dims))
    axes = [np.unique(nodes[:, d]).astype(float) for d in range(3)]
    return u, axes, ok, secs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", required=True)
    ap.add_argument("--voxel-um", type=float, required=True)
    ap.add_argument("--cylinder", nargs="+", type=float, default=[80, 16])
    ap.add_argument("--z", default="12:176")
    ap.add_argument("--noise", type=float, default=0.02)
    ap.add_argument("--equalise", action="store_true")
    ap.add_argument("--processes", type=int, default=1, help="spam processes (BRIDGE runs in one process)")
    ap.add_argument("--out", default=str(ROOT / "output" / "dvc_validation" / "spam_comparison"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vol = read_volume(a.scan).astype(np.float32)
    mask = material_mask(vol.shape, a.cylinder, a.z)
    lo, hi = np.percentile(vol[mask], [1, 99])
    noise_sd = a.noise * (hi - lo)
    S = vol.shape
    cases = [("x shift 0.2", lambda: W.imposed_field("translation", S, translation=(0, 0, 0.2))),
             ("x shift 0.5", lambda: W.imposed_field("translation", S, translation=(0, 0, 0.5))),
             ("shift (0.4, 1.3, -2.2)", lambda: W.imposed_field("translation", S, translation=(0.4, 1.3, -2.2))),
             ("compression Z 1%", lambda: W.imposed_field("uniform_strain", S, axis=0, strain=-0.01)),
             ("tension X 1%", lambda: W.imposed_field("uniform_strain", S, axis=2, strain=0.01))]
    block, step = 24, 12
    rows = []
    for i, (name, mk) in enumerate(cases):
        u = mk().astype(np.float32)
        rng = np.random.default_rng(100 + i)
        im1 = vol + rng.normal(0, noise_sd, S).astype(np.float32)
        im2 = W.deform(vol, u) + rng.normal(0, noise_sd, S).astype(np.float32)
        if a.equalise:
            im1, im2 = W.equalise_contrast(im1), W.equalise_contrast(im2)
        truth = lambda pts: W.reference_displacement(u, pts)
        t0 = time.perf_counter()
        res = run_dvc(im1, im2, block=block, step=step, mask=mask, refine=True)
        t_b = time.perf_counter() - t0
        rb = score(res.u, [np.asarray(x, float) for x in res.axes], np.ones(res.u.shape[1:], bool), truth, step, block, mask)
        rb.update(code="BRIDGE", case=name, seconds=round(t_b, 1), nodes_total=int(res.u[0].size))
        us, axes, ok, t_s = run_spam(im1.astype(np.float32), im2.astype(np.float32), step, block // 2, a.processes)
        rs = score(us, axes, ok, truth, step, block + 1, mask)
        rs.update(code="spam", case=name, seconds=round(t_s, 1), nodes_total=int(ok.size), processes=a.processes)
        for r in (rb, rs):
            rows.append(r)
            print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        (out / "results.json").write_text(json.dumps({"scan": Path(a.scan).name, "voxel_um": a.voxel_um,
                                                      "noise_fraction": a.noise, "equalise": a.equalise,
                                                      "block": block, "step": step, "cpu_count": os.cpu_count(),
                                                      "rows": rows}, indent=1))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [c[0] for c in cases]
    x = np.arange(len(names))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, (code, col) in enumerate((("BRIDGE", "#1D5C8C"), ("spam", "#E0662E"))):
        rr = [next(r for r in rows if r["code"] == code and r["case"] == n) for n in names]
        ax[0].bar(x + (k - 0.5) * 0.38, [r["rmse_vox"] for r in rr], 0.38, color=col, label=code)
        ax[1].bar(x + (k - 0.5) * 0.38, [r["seconds"] for r in rr], 0.38, color=col, label=code)
    ax[0].set_ylabel("displacement RMSE (voxel)")
    ax[1].set_ylabel("run time (s)")
    for axx in ax:
        axx.set_xticks(x, names, rotation=25, ha="right", fontsize=8)
        axx.legend()
    fig.suptitle(f"BRIDGE DVC against spam local DVC on the same images (concrete, {a.voxel_um:g} µm, "
                 f"{a.noise * 100:g}% noise{', equalised' if a.equalise else ''}; spam {a.processes} process)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_spam_comparison.png", dpi=150)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
