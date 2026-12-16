"""
Accuracy of the DVC on a real scan by imposed (virtual) deformation.

When only one scan of a specimen is available, the usual way to measure the
error of a DVC code on that material's texture is to deform the scan by a
known field, add independent noise to both copies, and compare what the DVC
measures with what was imposed. This script runs a standard set of such
tests on any 3D scan:

  * sub-voxel translations 0 to 0.5 voxel (peak-locking check), with and
    without the Gauss-Newton refinement;
  * a general translation;
  * uniform compression along Z (0.5, 1, 2%) and tension along X (1%);
  * a smooth random field;
  * the block-size sweep (16, 24, 32 voxels) for one translation and one
    strain.

Systematic error is the mean error over the blocks and random error its
standard deviation, for displacement (voxels and µm) and for strain.

Example (DVC Challenge / spam concrete, neutron, bin 8):

    python scripts/dvc_known_deformation.py \\
        --scan dvc-data/tiff_files/Neutron_Concrete_bin8.tif --voxel-um 97 \\
        --cylinder 82 18 --z 10:178 --out output/dvc_validation/concrete_bin8

Output: results.json, results.csv, fig_dvc_validation.png.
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

from trabecular import dvc_workflow as W  # noqa: E402
from trabecular.benchmark import read_volume, run_dvc  # noqa: E402


# ── Inputs ───────────────────────────────────────────────────────────────────

def material_mask(shape, cylinder=None, z=None):
    """Voxels inside the material: an optional annulus about the XY centre
    (outer radius, optional inner radius, in voxels) and an optional Z range."""
    m = np.ones(shape, bool)
    if cylinder:
        r_out = float(cylinder[0])
        r_in = float(cylinder[1]) if len(cylinder) > 1 else 0.0
        yy, xx = np.indices(shape[1:], dtype=float)
        r = np.hypot(yy - (shape[1] - 1) / 2, xx - (shape[2] - 1) / 2)
        m &= ((r <= r_out) & (r >= r_in))[None]
    if z:
        z0, z1 = (int(t) for t in z.split(":"))
        keep = np.zeros(shape[0], bool)
        keep[z0:z1] = True
        m &= keep[:, None, None]
    return m


def block_fraction(mask, axes, block):
    """Fraction of each block that lies in the material, on the block grid."""
    from scipy.ndimage import uniform_filter
    f = uniform_filter(mask.astype(np.float32), size=block, mode="constant")
    # an even block labelled c covers [c - b/2, c + b/2): its centre is c - 0.5
    # uniform_filter's window for an even size b at i is [i - b/2, i + b/2 - 1],
    # the same as the block labelled i, whose centre is i - 0.5
    off = 0.5 if block % 2 == 0 else 0.0
    idx = [np.clip(np.rint(np.asarray(a) + off).astype(int), 0, mask.shape[d] - 1)
           for d, a in enumerate(axes)]
    return f[np.ix_(*idx)]


# ── One test ─────────────────────────────────────────────────────────────────

def run_case(ref, mask, u, block, step, noise_sd, seed, refine=True, min_fraction=0.9,
             voxel_um=None, equalise=False):
    rng = np.random.default_rng(seed)
    a = ref + rng.normal(0, noise_sd, ref.shape).astype(np.float32)
    b = W.deform(ref, u) + rng.normal(0, noise_sd, ref.shape).astype(np.float32)
    if equalise:
        a, b = W.equalise_contrast(a), W.equalise_contrast(b)
    t0 = time.perf_counter()
    res = run_dvc(a, b, block=block, step=step, mask=mask, refine=refine)
    secs = time.perf_counter() - t0
    frac = block_fraction(mask, res.axes, block)
    use = (frac >= min_fraction) & np.all(np.isfinite(res.u), axis=0)
    pts = res.points()
    true = W.reference_displacement(u, pts).T.reshape(res.u.shape)
    err = (res.u - true)[:, use]                                 # (3, n)
    out = {"block": block, "step": step, "refine": refine, "equalise": equalise, "noise_sd": float(noise_sd),
           "blocks_scored": int(use.sum()), "blocks_total": int(use.size), "seconds": round(secs, 1)}
    for d, name in enumerate(("z", "y", "x")):
        out[f"bias_u{name}_vox"] = float(err[d].mean())
        out[f"sd_u{name}_vox"] = float(err[d].std())
    mag = np.sqrt(np.sum(err ** 2, axis=0))
    out["rmse_vox"] = float(np.sqrt(np.mean(mag ** 2)))
    if voxel_um:
        out["rmse_um"] = out["rmse_vox"] * voxel_um
    # strain: compare with the gradient of the imposed field on the same grid
    from trabecular.benchmark import strain_from_grid
    e_true = strain_from_grid(true, step)
    # Central differences use both neighbours, so a strain is scored only where
    # the block and its six neighbours are all scored blocks (neighbours outside
    # the material would otherwise bias the gradient at its edge).
    inner = use.copy()
    for d in range(3):
        for sh in (1, -1):
            nb = np.roll(use, sh, axis=d)
            edge = [slice(None)] * 3
            edge[d] = slice(0, 1) if sh == 1 else slice(-1, None)
            nb[tuple(edge)] = False
            inner &= nb
    for c in ("ezz", "eyy", "exx", "eyz", "exz", "exy"):
        if c in res.strain and inner.any():
            de = (res.strain[c] - e_true[c])[inner]
            de = de[np.isfinite(de)]
            out[f"bias_{c}"] = float(de.mean()) if de.size else None
            out[f"sd_{c}"] = float(de.std()) if de.size else None
            out[f"true_{c}"] = float(np.mean(e_true[c][inner]))
            out[f"measured_{c}"] = float(np.nanmean(res.strain[c][inner]))
    return out, res, use


def cases(shape, sweep=True):
    """(group, name, field factory, block, refine). Fields are built one at a
    time when the case runs: each is 3 x the volume in float64."""
    S = shape

    def shift(t):
        return lambda: W.imposed_field("translation", S, translation=t)

    def strain(axis, e):
        return lambda: W.imposed_field("uniform_strain", S, axis=axis, strain=e)

    t = []
    for f in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        t.append(("subvoxel", f"x shift {f:.1f}", shift((0, 0, f)), 24, True))
        t.append(("subvoxel_norefine", f"x shift {f:.1f}, no refinement", shift((0, 0, f)), 24, False))
    t.append(("translation", "shift (0.4, 1.3, -2.2)", shift((0.4, 1.3, -2.2)), 24, True))
    for e in (-0.005, -0.01, -0.02):
        t.append(("strain", f"compression Z {abs(e) * 100:.1f}%", strain(0, e), 24, True))
    t.append(("strain", "tension X 1.0%", strain(2, 0.01), 24, True))
    t.append(("random", "smooth random, max 2 voxels",
              lambda: W.imposed_field("smooth_random", S, amplitude=2.0, sigma=16.0, seed=3), 24, True))
    if sweep:
        for b in (16, 32):
            t.append(("block_sweep", f"shift (0.4, 1.3, -2.2), block {b}", shift((0.4, 1.3, -2.2)), b, True))
            t.append(("block_sweep", f"compression Z 1.0%, block {b}", strain(0, -0.01), b, True))
    return t


# ── Report ───────────────────────────────────────────────────────────────────

def figure(rows, ref, mask, example, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paper_style import apply, panel
    apply()
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.4))
    z = ref.shape[0] // 2
    ax[0].imshow(ref[z], cmap="gray")
    ax[0].contour(mask[z], levels=[0.5], colors="#E0662E", linewidths=0.8)
    ax[0].set_title("mid slice, scored region outlined", loc="left")
    ax[0].axis("off")

    for key, lab, col in (("subvoxel", "with refinement", "#1D5C8C"),
                          ("subvoxel_norefine", "phase correlation only", "#94A3B8")):
        r = [x for x in rows if x["group"] == key]
        f = [x["imposed_x"] for x in r]
        ax[1].plot(f, [x["bias_ux_vox"] for x in r], "o-", color=col, label=f"bias, {lab}")
        ax[1].plot(f, [x["sd_ux_vox"] for x in r], "s--", color=col, label=f"SD, {lab}")
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_xlabel("imposed sub-voxel shift (voxel)")
    ax[1].set_ylabel("error in $u_x$ (voxel)")
    ax[1].set_title("sub-voxel accuracy", loc="left")
    ax[1].legend(fontsize=9)

    r = [x for x in rows if x["group"] == "strain" and x.get("true_ezz") is not None]
    for x in r:
        c = "ezz" if "Z" in x["case"] else "exx"
        ax[2].errorbar(x[f"true_{c}"] * 100, x[f"measured_{c}"] * 100, yerr=x[f"sd_{c}"] * 100,
                       fmt="o", color="#1D5C8C", capsize=3)
    lim = max(abs(x.get("true_ezz", 0)) for x in r) * 100 * 1.2 if r else 2
    ax[2].plot([-lim, lim], [-lim, lim], color="#94A3B8", lw=1)
    ax[2].set_xlabel("imposed strain (%)")
    ax[2].set_ylabel("measured strain (%) ± SD")
    ax[2].set_title("uniform strain, sub-volume 24", loc="left")

    sw = {}
    for x in rows:
        if x["group"] in ("block_sweep", "translation", "strain") and x.get("sd_ezz") is not None and (
                "shift (0.4" in x["case"] or "compression Z 1.0%" in x["case"]):
            kind = "shift" if "shift" in x["case"] else "strain"
            sw.setdefault(kind, []).append(x)
    if sw:
        a2 = ax[3].twinx()
        s = sorted(sw.get("shift", []), key=lambda x: x["block"])
        e = sorted(sw.get("strain", []), key=lambda x: x["block"])
        ax[3].plot([x["block"] for x in s], [x["rmse_vox"] for x in s], "o-", color="#1D5C8C",
                   label="displacement RMSE (shift)")
        a2.plot([x["block"] for x in e], [x["sd_ezz"] * 1e6 for x in e], "s--", color="#E0662E",
                label="$\\varepsilon_{zz}$ random error (1% compression)")
        ax[3].set_xlabel("sub-volume size (voxels)")
        ax[3].set_ylabel("displacement RMSE (voxel)", color="#1D5C8C")
        a2.set_ylabel("strain SD (µε)", color="#E0662E")
        ax[3].set_title("sub-volume size", loc="left")
    for a_, l in zip(ax, "abcd"):
        panel(a_, l, x=-0.05 if l == "a" else -0.22, y=1.1)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(path)          # the title (scan, voxel size, noise) is given in the caption
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", required=True)
    ap.add_argument("--voxel-um", type=float, required=True)
    ap.add_argument("--key", help="variable name in .mat/.h5")
    ap.add_argument("--crop", help="z0:z1,y0:y1,x0:x1 (applied first)")
    ap.add_argument("--cylinder", nargs="+", type=float, metavar="R",
                    help="score only inside this annulus about the XY centre: R_OUT [R_IN] in voxels")
    ap.add_argument("--z", help="score only in this Z range, z0:z1")
    ap.add_argument("--noise", type=float, default=0.02,
                    help="independent Gaussian noise added to each copy, as a fraction of the "
                         "1-99%% grey range (default 0.02)")
    ap.add_argument("--quick", action="store_true", help="skip the block-size sweep")
    ap.add_argument("--equalise", action="store_true",
                    help="equalise local contrast of both copies before correlating "
                         "(trabecular.dvc_workflow.equalise_contrast)")
    ap.add_argument("--only", help="comma-separated groups to run")
    ap.add_argument("--plot-only", action="store_true",
                    help="redraw the figure from results.json in --out, without new runs")
    ap.add_argument("--out", default="output/dvc_validation")
    a = ap.parse_args(argv)

    from trabecular.benchmark import parse_crop
    vol = read_volume(a.scan, key=a.key).astype(np.float32)
    if a.crop:
        vol = vol[parse_crop(a.crop)]
    mask = material_mask(vol.shape, a.cylinder, a.z)
    if a.plot_only:
        d = json.loads((Path(a.out) / "results.json").read_text())
        figure(d["cases"], vol, material_mask(vol.shape, d["meta"]["cylinder"], d["meta"]["z"]), None,
               Path(a.out) / "fig_dvc_validation.png", "")
        print(f"redrawn in {a.out}")
        return
    lo, hi = np.percentile(vol[mask], [1, 99])
    noise_sd = a.noise * (hi - lo)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    example = None
    todo = cases(vol.shape, sweep=not a.quick)
    if a.only:
        keep = set(a.only.split(","))
        todo = [c for c in todo if c[0] in keep]
    for i, (group, name, make_u, block, refine) in enumerate(todo):
        u = make_u().astype(np.float32)
        r, res, use = run_case(vol, mask, u, block, block // 2, noise_sd, seed=i, refine=refine,
                               voxel_um=a.voxel_um, equalise=a.equalise)
        r.update({"group": group, "case": name, "imposed_x": float(u[2].mean()) if group.startswith("subvoxel") else None})
        rows.append(r)
        print(f"{name:45s} block {block:2d}  RMSE {r['rmse_vox']:.4f} vox  "
              f"({r.get('rmse_um', 0):.2f} um)  blocks {r['blocks_scored']}  {r['seconds']} s", flush=True)
        if group == "random":
            example = (res, use)

    meta = {"scan": str(a.scan), "voxel_um": a.voxel_um, "shape_zyx": list(vol.shape),
            "scored_voxels": int(mask.sum()), "noise_fraction": a.noise, "noise_sd_grey": float(noise_sd),
            "cylinder": a.cylinder, "z": a.z, "crop": a.crop, "equalise": a.equalise}
    (out / "results.json").write_text(json.dumps({"meta": meta, "cases": rows}, indent=1, default=float))
    keys = sorted({k for r in rows for k in r})
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    figure(rows, vol, mask, example, out / "fig_dvc_validation.png",
           f"{Path(a.scan).name}: imposed-deformation tests, {a.voxel_um:g} µm voxels, "
           f"{a.noise * 100:g}% noise" + (", contrast equalised" if a.equalise else ""))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
