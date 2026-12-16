"""
Redraw paper figures from saved results, without rerunning the analyses.

Revised after supervisor feedback (December 2026): panel letters on the
figures, larger text, and displacement rather than local strain in the case
studies (local strain is noisier because it is obtained by differentiating
the displacement field; it is still written to the results files).

    # Fig. 8: BRIDGE against BoneJ (Bland-Altman)
    python scripts/paper_figures.py fig8 --set validation/bonej_comparison/paper_set

    # Fig. 15: end-to-end case study (needs case_fields.npz, written by
    # scripts/end_to_end_case.py from this version on)
    python scripts/paper_figures.py fig15 --case output/end_to_end

    # Fig. 16: loaded porcine vertebrae. --example is the DVC and FE folders
    # of the specimen shown in (a) and (b); --summary is the folder written by
    # scripts/porcine_summary.py
    python scripts/paper_figures.py fig16 --example output/porcine_case output/porcine_case_bin3 \
        --summary output/porcine_summary --out output/paper_figures

Each command writes PNG files (300 dpi) to --out (default output/paper_figures).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from paper_style import BLUE, GREEN, GREY, ORANGE, apply, panel  # noqa: E402

COMP = ("z", "y", "x")


def _identity(ax, x, y):
    v = np.concatenate([np.ravel(x), np.ravel(y)])
    v = v[np.isfinite(v)]
    lo, hi = float(v.min()), float(v.max())
    pad = 0.05 * (hi - lo or 1.0)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=GREY, lw=0.8, ls="--", zorder=0)


def interp(u, axes, pts):
    """Trilinear interpolation of a (3, nz, ny, nx) grid at points (N, 3) in voxels
    (same as porcine_case_dvc.interp, repeated so that redrawing needs no analysis code)."""
    from scipy.interpolate import RegularGridInterpolator
    out = np.empty((len(pts), 3))
    for d in range(3):
        out[:, d] = RegularGridInterpolator(axes, u[d], bounds_error=False, fill_value=np.nan)(pts)
    return out


# ── Fig. 8 ───────────────────────────────────────────────────────────────────
BONEJ_KEYS = ("BVTV", "TbTh_um", "TbSp_um", "ConnD_per_mm3", "DA", "SMI")   # SMI shown, not scored
BONEJ_LABEL = {"BVTV": "BV/TV", "TbTh_um": "Tb.Th (µm)", "TbSp_um": "Tb.Sp (µm)",
               "ConnD_per_mm3": "Conn.D (mm$^{-3}$)", "DA": "DA", "SMI": "SMI"}
KIND = {"real": ("real cubes", BLUE, "o"), "synthetic": ("synthetic cubes", ORANGE, "s"),
        "phantom": ("phantoms", GREEN, "^")}


def fig8(pairs: dict, rows: list, path: Path, keys=BONEJ_KEYS):
    """Bland-Altman plots, one panel per measure. ``pairs[k] = (bridge, bonej, kinds)``."""
    apply()
    keys = [k for k in keys if k in pairs]
    ncol = 3
    nrow = int(np.ceil(len(keys) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(12.5, 4.1 * nrow))
    axs = np.atleast_2d(axs)
    for i, k in enumerate(keys):
        ax = axs.ravel()[i]
        x, y, kinds = pairs[k]
        m, d = (x + y) / 2, x - y
        for kd, (lab, col, mk) in KIND.items():
            s = [j for j, t in enumerate(kinds) if t == kd]
            if s:
                ax.scatter(m[s], d[s], s=42, color=col, marker=mk, label=lab, edgecolor="white", lw=0.5, zorder=3)
        r = next(q for q in rows if q["measure"] == k)
        ax.axhline(r["bias"], color="#334155", lw=1.2)
        for v in (r["loa_low"], r["loa_high"]):
            ax.axhline(v, color="#334155", lw=1, ls="--")
        ax.set_xlabel(f"mean of BRIDGE and BoneJ, {BONEJ_LABEL[k]}")
        ax.set_ylabel("BRIDGE − BoneJ")
        rel = r["mean_rel_pct"]
        b = "bias below 0.01%" if abs(rel) < 0.01 else f"bias {r['bias']:+.3g} ({rel:+.1f}%)"
        ax.set_title(f"{BONEJ_LABEL[k]}: {b}", loc="left", pad=16)
        panel(ax, "abcdefgh"[i], x=-0.2)
    for ax in axs.ravel()[len(keys):]:
        ax.set_visible(False)
    h, l = axs.ravel()[0].get_legend_handles_labels()
    if len(keys) < axs.size:   # legend in the empty panel
        axs.ravel()[-1].set_visible(True)
        axs.ravel()[-1].axis("off")
        axs.ravel()[-1].legend(h + [plt.Line2D([], [], color="#334155", lw=1.2),
                                    plt.Line2D([], [], color="#334155", lw=1, ls="--")],
                               l + ["bias", "95% limits of agreement"], loc="center", fontsize=11)
    else:
        axs.ravel()[0].legend()
    fig.tight_layout(w_pad=2.5, h_pad=2.0)
    fig.savefig(path)
    plt.close(fig)
    return path


def fig8_from_set(set_dir: Path, out: Path):
    def read(p):
        with open(p) as fh:
            return {r["name"]: r for r in csv.DictReader(fh)}
    ours, bj = read(set_dir / "expected.csv"), read(set_dir / "bonej.csv")
    rows, pairs = [], {}
    for k in BONEJ_KEYS:
        x, y, kinds = [], [], []
        for n, r in ours.items():
            v = bj.get(n, {}).get(k, "")
            if v.strip():
                x.append(float(r[k])); y.append(float(v)); kinds.append(r["kind"])
        if not x:
            continue
        x, y = np.array(x), np.array(y)
        d = x - y
        sd = d.std(ddof=1) if len(x) > 1 else 0.0
        rel = d / np.where(y != 0, np.abs(y), np.nan) * 100
        rows.append({"measure": k, "bias": d.mean(), "loa_low": d.mean() - 1.96 * sd,
                     "loa_high": d.mean() + 1.96 * sd, "mean_rel_pct": float(np.nanmean(rel))})
        pairs[k] = (x, y, kinds)
    return fig8(pairs, rows, out / "fig08_bonej_bland_altman.png")


# ── Fig. 15 ──────────────────────────────────────────────────────────────────
def fig15(npz_path: Path, path: Path):
    """End-to-end case study with displacement (not strain) in (c)-(e)."""
    apply()
    f = np.load(npz_path)
    vox = float(f["voxel_um"])
    fig, ax = plt.subplots(2, 3, figsize=(14, 8.8))
    ax[0, 0].imshow(f["scan_slice"], cmap="gray", origin="lower")
    ax[0, 0].contour(f["mask_slice"], levels=[0.5], colors=ORANGE, linewidths=0.6)
    ax[0, 1].imshow(f["syn_slice"], cmap="gray", origin="lower")
    for a_ in ax[0, :2]:
        a_.set_xticks([]); a_.set_yticks([])
    ax[0, 0].set_title("real scan and segmentation")
    ax[0, 1].set_title("matched synthetic bone")
    axes = [f["axes_z"], f["axes_y"], f["axes_x"]]
    k = len(axes[1]) // 2
    ut, um = f["u_true"][0] * vox, f["u_dvc"][0] * vox         # axial displacement, µm
    vmin, vmax = np.nanpercentile(ut, 1), np.nanpercentile(ut, 99)   # same scale for FE and DVC
    ext = [axes[2][0] * vox / 1000, axes[2][-1] * vox / 1000, axes[0][0] * vox / 1000, axes[0][-1] * vox / 1000]
    for a_, fld, t in ((ax[0, 2], ut, "micro-FE axial displacement (µm)"), (ax[1, 0], um, "DVC axial displacement (µm)")):
        im = a_.imshow(fld[:, k, :], cmap="viridis", vmin=vmin, vmax=vmax, origin="lower", extent=ext, aspect="auto")
        a_.set_xlabel("x (mm)"); a_.set_ylabel("z (mm)")
        a_.set_title(t, loc="left")
        fig.colorbar(im, ax=a_, fraction=0.046)
    inner = f["inner"]
    rr = []
    for c, (n, col) in enumerate(zip(COMP, (BLUE, ORANGE, GREEN))):
        x_, y_ = f["u_true"][c][inner] * vox, f["u_dvc"][c][inner] * vox
        ok = np.isfinite(x_) & np.isfinite(y_)
        r = np.corrcoef(x_[ok], y_[ok])[0, 1]
        rr.append(r)
        ax[1, 1].scatter(x_[ok], y_[ok], s=10, color=col, label=f"$u_{n}$ (r = {r:.3f})", alpha=0.8)
    _identity(ax[1, 1], f["u_true"][:, inner] * vox, f["u_dvc"][:, inner] * vox)
    # the transverse displacements span only a few micrometres: show them enlarged in an inset
    ins = ax[1, 1].inset_axes([0.55, 0.08, 0.42, 0.42])
    for c in (1, 2):
        x_, y_ = f["u_true"][c][inner] * vox, f["u_dvc"][c][inner] * vox
        ins.scatter(x_, y_, s=6, color=(ORANGE, GREEN)[c - 1], alpha=0.8)
    _identity(ins, f["u_true"][1:, inner] * vox, f["u_dvc"][1:, inner] * vox)
    ins.set_title("$u_y$, $u_x$ enlarged", fontsize=9)
    ins.tick_params(labelsize=8)
    ax[1, 1].set_xlabel("micro-FE displacement (µm)")
    ax[1, 1].set_ylabel("DVC displacement (µm)")
    ax[1, 1].set_title("DVC against micro-FE, interior sub-volumes", loc="left")
    ax[1, 1].legend(loc="upper left")
    Z = f["pcs"]
    ax[1, 2].scatter(Z[:, 0], Z[:, 1], s=18, color=GREEN)
    ax[1, 2].set_xlabel("PC 1"); ax[1, 2].set_ylabel("PC 2")
    ax[1, 2].set_title("cubes of the real bone (PCA)", loc="left")
    for a_, l in zip(ax.ravel(), "abcdef"):
        panel(a_, l, x=-0.35 if l in "ab" else -0.2)
    fig.tight_layout(w_pad=2.0, h_pad=2.2)
    fig.savefig(path)
    plt.close(fig)
    return rr


# ── Fig. 16 ──────────────────────────────────────────────────────────────────
# (a) one vertebra: BRIDGE and spam against BoneDVC; (b) the same vertebra:
# micro-FE against DVC displacement; (c) all vertebrae. Displacement only, no
# strain panels, and vertebrae numbered rather than named (supervisor feedback).
def fig16a(dvc_dir: Path, path: Path, letter="a"):
    apply()
    res = json.loads((dvc_dir / "results.json").read_text())
    vox = float(res["voxel_um"])
    d = np.load(dvc_dir / "dvc_fields.npz")
    axb = [d["axes_bridge_z"], d["axes_bridge_y"], d["axes_bridge_x"]]
    axs = [d["axes_spam_z"], d["axes_spam_y"], d["axes_spam_x"]]
    p, ubone = d["bonedvc_pts"], d["bonedvc_u_um"]
    mb, ms = interp(d["u_bridge"], axb, p) * vox, interp(d["u_spam"], axs, p) * vox
    c = res["comparison"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.3))
    for k, n in enumerate(COMP):
        ax[k].scatter(ubone[:, k], mb[:, k], s=18, color=BLUE, label="BRIDGE")
        ax[k].scatter(ubone[:, k], ms[:, k], s=18, color=ORANGE, marker="^", label="spam")
        _identity(ax[k], ubone[:, k], np.r_[mb[:, k], ms[:, k]])
        ax[k].set_xlabel(f"BoneDVC $u_{n}$ (µm)")
        ax[k].set_ylabel(f"measured $u_{n}$ (µm)")
        ax[k].set_title(f"$u_{n}$: r = {c['BRIDGE_vs_BoneDVC'][f'r_u{n}']:.2f} (BRIDGE), "
                        f"{c['spam_vs_BoneDVC'][f'r_u{n}']:.2f} (spam)", loc="left", fontsize=10.5)
    ax[0].legend(loc="upper left")
    if letter:
        panel(ax[0], letter, x=-0.25)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(path)
    plt.close(fig)
    return path


def fig16b(dvc_dir: Path, fe_dir: Path, path: Path, letter="b"):
    apply()
    res = json.loads((dvc_dir / "results.json").read_text())
    vox, step = float(res["voxel_um"]), float(res["step"])
    fres = json.loads((fe_dir / "fe_results.json").read_text())
    fe = np.load(fe_dir / "fe_fields.npz")
    ufe, ud = fe["u_fe"], fe["u_dvc"]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4.3))
    ok = np.isfinite(ufe[0]) & np.isfinite(ud[0])
    ax[0].scatter(ud[0][ok] * vox, ufe[0][ok] * vox, s=18, color=BLUE)
    _identity(ax[0], ud[0][ok] * vox, ufe[0][ok] * vox)
    ax[0].set_xlabel("DVC $u_z$ (µm)")
    ax[0].set_ylabel("micro-FE $u_z$ (µm)")
    ax[0].set_title(f"r = {fres['uz']['r']:.2f}, RMS difference {fres['uz']['rmse_um']:.1f} µm", loc="left")
    mid = ufe.shape[2] // 2
    z_mm = np.arange(ufe.shape[1]) * step * vox / 1000.0
    ax[1].plot(np.nanmean(ud[0][:, mid], axis=1) * vox, z_mm, "o-", color=BLUE, label="DVC")
    ax[1].plot(np.nanmean(ufe[0][:, mid], axis=1) * vox, z_mm, "s--", color=ORANGE, label="micro-FE")
    ax[1].set_xlabel("$u_z$ (µm), mean over x")
    from matplotlib.ticker import MaxNLocator
    for a_ in ax:
        a_.xaxis.set_major_locator(MaxNLocator(5))
    ax[1].set_ylabel("height in the region (mm)")
    ax[1].legend()
    if letter:
        panel(ax[0], letter, x=-0.25)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(path)
    plt.close(fig)
    return path


def fig16c(rows: list, path: Path, letter="c"):
    apply()
    x = np.arange(len(rows))
    names = [str(i + 1) for i in x]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.3))
    ax[0].bar(x - 0.2, [r["bridge_rmse_um"] for r in rows], 0.4, color=BLUE, label="BRIDGE")
    ax[0].bar(x + 0.2, [r["spam_rmse_um"] for r in rows], 0.4, color=ORANGE, label="spam")
    ax[0].set_ylabel("RMS difference from BoneDVC (µm)")
    ax[0].legend()
    for kk, (n, col) in enumerate((("z", BLUE), ("y", GREY), ("x", "#94A3B8"))):
        ax[1].bar(x + (kk - 1) * 0.27, [r[f"fe_r_u{n}"] for r in rows], 0.27, color=col, label=f"$u_{n}$")
    ax[1].set_ylim(0.3, 1.0)
    ax[1].set_ylabel("r, micro-FE against DVC")
    ax[1].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    for a_ in ax:
        a_.set_xticks(x, names)
        a_.set_xlabel("vertebra")
    if letter:
        panel(ax[0], letter, x=-0.22)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(path)
    plt.close(fig)
    return path


def fig16(dvc_dir: Path, fe_dir: Path, summary_dir: Path | None, out: Path):
    ps = [fig16a(dvc_dir, out / "fig16a.png"), fig16b(dvc_dir, fe_dir, out / "fig16b.png")]
    if summary_dir:
        rows = json.loads((Path(summary_dir) / "summary.json").read_text())["rows"]
        ps.append(fig16c(rows, out / "fig16c.png"))
    return ps


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s8 = sub.add_parser("fig8"); s8.add_argument("--set", required=True)
    s15 = sub.add_parser("fig15"); s15.add_argument("--case", required=True)
    s16 = sub.add_parser("fig16")
    s16.add_argument("--example", nargs=2, required=True, metavar=("DVC_DIR", "FE_DIR"))
    s16.add_argument("--summary", default=None)
    for s in (s8, s15, s16):
        s.add_argument("--out", default=str(ROOT / "output" / "paper_figures"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "fig8":
        print(fig8_from_set(Path(a.set), out))
    elif a.cmd == "fig15":
        rr = fig15(Path(a.case) / "case_fields.npz", out / "fig15_case_study.png")
        print("displacement r (z, y, x):", [round(r, 3) for r in rr])
    else:
        print(fig16(Path(a.example[0]), Path(a.example[1]), Path(a.summary) if a.summary else None, out))


if __name__ == "__main__":
    main()
