"""
Strain maps on one slice of a real scan under an imposed 1% tension, with and
without local contrast equalisation, to show the bias that uneven contrast
gives a block-matching DVC.

The scan is deformed by a uniform 1% tension along X, independent noise is
added to both copies, and the DVC (block 24, step 12, Gauss-Newton
refinement) is run twice, once on the raw images and once after
trabecular.dvc_workflow.equalise_contrast. The figure shows the slice, the
measured exx on the block grid at that slice for both runs, and the mean
measured exx against distance from the axis of the cylinder.

    python scripts/dvc_equalisation_maps.py --scan dvc-data/tiff_files/Neutron_Concrete_bin8.tif \
        --voxel-um 97 --cylinder 80 16 --z 12:176 --out output/dvc_validation/equalisation_maps

Writes results.json and fig_equalisation_maps.png.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from trabecular import dvc_workflow as W  # noqa: E402
from trabecular.benchmark import read_volume  # noqa: E402
from dvc_known_deformation import material_mask, run_case  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan", required=True)
    ap.add_argument("--voxel-um", type=float, required=True)
    ap.add_argument("--cylinder", nargs="+", type=float, default=[80, 16])
    ap.add_argument("--z", default="12:176")
    ap.add_argument("--strain", type=float, default=0.01)
    ap.add_argument("--noise", type=float, default=0.02)
    ap.add_argument("--block", type=int, default=24)
    ap.add_argument("--out", default=str(ROOT / "output" / "dvc_validation" / "equalisation_maps"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vol = read_volume(a.scan).astype(np.float32)
    mask = material_mask(vol.shape, a.cylinder, a.z)
    lo, hi = np.percentile(vol[mask], [1, 99])
    noise_sd = a.noise * (hi - lo)
    u = W.imposed_field("uniform_strain", vol.shape, axis=2, strain=a.strain).astype(np.float32)
    expected = a.strain / (1 - a.strain)          # Lagrangian, as read on the reference grid
    runs = {}
    for eq in (False, True):
        r, res, use = run_case(vol, mask, u, a.block, a.block // 2, noise_sd, seed=11,
                               voxel_um=a.voxel_um, equalise=eq)
        exx = np.where(use, res.strain["exx"], np.nan)
        cy, cx = (vol.shape[1] - 1) / 2, (vol.shape[2] - 1) / 2
        ZZ, YY, XX = np.meshgrid(*res.axes, indexing="ij")
        rad = np.hypot(YY - cy, XX - cx)
        bins = np.arange(a.cylinder[1] if len(a.cylinder) > 1 else 0, a.cylinder[0] + 1, 8)
        prof = []
        for r0, r1 in zip(bins[:-1], bins[1:]):
            sel = np.isfinite(exx) & (rad >= r0) & (rad < r1)
            prof.append({"r_mid_vox": float((r0 + r1) / 2), "n": int(sel.sum()),
                         "exx_mean": float(np.nanmean(exx[sel])) if sel.any() else None})
        runs["equalised" if eq else "raw"] = {"summary": r, "profile": prof,
                                              "exx": exx, "axes": [np.asarray(x) for x in res.axes]}
        print(("equalised" if eq else "raw"), r["measured_exx"], expected, flush=True)
    # local contrast of the scan: standard deviation in a block-sized window
    from scipy.ndimage import uniform_filter
    v = vol.astype(np.float64)
    m1 = uniform_filter(v, a.block)
    sd = np.sqrt(np.maximum(uniform_filter(v * v, a.block) - m1 * m1, 0))
    zc = int(np.mean([int(t) for t in a.z.split(":")]))
    res_json = {"scan": Path(a.scan).name, "voxel_um": a.voxel_um, "strain_imposed": a.strain,
                "exx_expected": expected, "block": a.block, "noise_fraction": a.noise,
                "raw": {k: v for k, v in runs["raw"]["summary"].items()}, "equalised": runs["equalised"]["summary"],
                "profile_raw": runs["raw"]["profile"], "profile_equalised": runs["equalised"]["profile"]}
    (out / "results.json").write_text(json.dumps(res_json, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paper_style import apply, panel
    apply()
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.8))
    sl = vol[zc]
    ax[0].imshow(sl, cmap="gray")
    ax[0].contour(mask[zc], levels=[0.5], colors="#E0662E", linewidths=0.8)
    ax[0].set_title("slice and scored region", loc="left")
    ax[0].axis("off")
    ax[1].imshow(sd[zc], cmap="magma")
    ax[1].set_title("local contrast (grey-level SD)", loc="left")
    ax[1].axis("off")
    vmin, vmax = expected * 100 - 0.25, expected * 100 + 0.25
    axes = runs["raw"]["axes"]
    iz = int(np.argmin(np.abs(axes[0] - zc)))
    ext = [axes[2][0], axes[2][-1], axes[1][-1], axes[1][0]]
    im = ax[2].imshow(runs["raw"]["exx"][iz] * 100, cmap="RdBu_r", vmin=vmin, vmax=vmax, extent=ext)
    ax[2].set_title(f"$\\varepsilon_{{xx}}$ (%), no equalisation\nmean {runs['raw']['summary']['measured_exx'] * 100:.3f}, imposed {expected * 100:.3f}", loc="left")
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    im = ax[3].imshow(runs["equalised"]["exx"][iz] * 100, cmap="RdBu_r", vmin=vmin, vmax=vmax, extent=ext)
    ax[3].set_title(f"$\\varepsilon_{{xx}}$ (%), equalised\nmean {runs['equalised']['summary']['measured_exx'] * 100:.3f}, imposed {expected * 100:.3f}", loc="left")
    fig.colorbar(im, ax=ax[3], fraction=0.046)
    for k in (2, 3):
        ax[k].set_xlabel("x (voxels)")
        ax[k].set_ylabel("y (voxels)")
    for a_, l in zip(ax, "abcd"):
        panel(a_, l, x=-0.14 if l in "ab" else -0.25, y=1.1 if l in "ab" else 1.04)
    fig.tight_layout(w_pad=2)
    fig.savefig(out / "fig_equalisation_maps.png")
    fig2, a2 = plt.subplots(figsize=(5.5, 4))
    for key, c in (("raw", "#E0662E"), ("equalised", "#1D5C8C")):
        p = [q for q in runs[key]["profile"] if q["exx_mean"] is not None]
        a2.plot([q["r_mid_vox"] * a.voxel_um / 1000 for q in p], [q["exx_mean"] * 100 for q in p], "o-", color=c,
                label="no equalisation" if key == "raw" else "equalised")
    a2.axhline(expected * 100, color="#334155", ls="--", lw=1, label="imposed")
    a2.set_xlabel("distance from cylinder axis (mm)")
    a2.set_ylabel("mean measured $\\varepsilon_{xx}$ (%)")
    a2.legend()
    fig2.tight_layout()
    fig2.savefig(out / "fig_equalisation_profile.png")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
