"""
Method and overview figures of the BRIDGE paper, drawn from the library and
from saved results so that every image in the paper comes from this
repository (December 2026 revision).

    python scripts/method_figures.py all                 # everything below
    python scripts/method_figures.py fig02 --scan data/real/VOI1/specimen01/Specimen1_VOI1_Scan1.dcm
    python scripts/method_figures.py fig03               # generator steps (about 1 min)
    python scripts/method_figures.py fig04               # boundary conditions and a micro-FE solution (about 2 min)
    python scripts/method_figures.py fig05 --scan ...    # DVC method on a vertebral scan
    python scripts/method_figures.py fig06               # quantum bridge (generates 24 samples, about 8 min)
    python scripts/method_figures.py fig09               # generator benchmark, from output/generator_comparison_v4
    python scripts/method_figures.py fig17               # run time and memory (data of Table 12)
    python scripts/method_figures.py figS3               # two-point correlation, from output/generator_comparison_v4
    python scripts/method_figures.py fig01 [--workflow my_workflow.png]
    python scripts/method_figures.py abstract            # graphical abstract

Figures are written to output/paper_figures as figNN.png (300 dpi). Fig. 1:
the four data panels are written to fig01_data.png; with --workflow, the
workflow drawing is placed on top and the result written to fig01.png.

Inputs (defaults): the VOI1 repeat scan of specimen 1 (data/real), the
generator benchmark (output/generator_comparison_v4), the loaded porcine case
(output/porcine_case), the zero-strain comparison (output/dvc_zero_strain_spam),
the case study (output/case_study/case_fields.npz) and Fig. 14's data
(output/bridge_analysis_rev/fig14_data.npz).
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
from matplotlib import patches  # noqa: E402

from paper_style import BLUE, GREEN, GREY, ORANGE, apply, panel  # noqa: E402

LIGHT = "#9DC3E6"
SCAN = ROOT / "data" / "real" / "VOI1" / "specimen01" / "Specimen1_VOI1_Scan1.dcm"
GC = ROOT / "output" / "generator_comparison_v4"
VOX = 39.0

# preset and generator names as used in the paper
NAMES = {"real_other": "Real bone, another specimen",
         "ours_perf15": "Perforated preset (p = 0.15)",
         "ours_aniso": "Matched preset (anisotropic, no perforation)",
         "ours_perf": "Anisotropic, p = 0.3",
         "ours_c1": "Isotropic",
         "ours_perf15_img": "Perforated, calibrated after imaging",
         "ours": "Isotropic, three closing passes",
         "voronoi_rods": "Voronoi rods", "voronoi_plates": "Voronoi plates", "gyroid": "Gyroid",
         "blobs": "Blobs (level-cut field)", "spinodoid": "Spinodoid"}
FEATURE_LABELS = {"BVTV": "BV/TV", "TbTh_um": "Tb.Th", "TbSp_um": "Tb.Sp", "TbN_per_mm": "Tb.N",
                  "BSBV_per_mm": "BS/BV", "ConnD_per_mm3": "Conn.D", "SMI": "SMI", "DA": "DA",
                  "corr_len_xy_um": "corr. length (xy)", "corr_len_z_um": "corr. length (z)"}


def _letter(ax, l, x=-0.02, lines=1):
    """Panel letter above a left-aligned title of ``lines`` lines."""
    panel(ax, l, x=x, y=1.05 + 0.085 * lines)


def _clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _scalebar(ax, px_per_mm, n_px, label="1 mm"):
    x0 = n_px * 0.95 - px_per_mm
    y0 = n_px * 0.06
    ax.plot([x0, x0 + px_per_mm], [y0, y0], color="white", lw=3, solid_capstyle="butt")
    ax.text(x0 + px_per_mm / 2, y0 + n_px * 0.03, label, color="white", ha="center", va="bottom", fontsize=9)


def read_scan(path):
    from compare_generators import read_scan as rs
    return np.asarray(rs(str(path)), np.float32)


# ── Fig. 2: from scan to morphometrics ──────────────────────────────────────
def fig02(scan: Path, out: Path, cube: int = 96):
    from compare_generators import screen_cube
    from trabecular.fe.measurements import measure_thickness
    apply()
    vol = read_scan(scan)
    nz, ny, nx = vol.shape
    best = None                     # the layer of cubes showing kept and rejected cubes
    for z0 in range(0, nz - cube + 1, cube):
        tiles = []
        for y in range(0, ny - cube + 1, cube):
            for x in range(0, nx - cube + 1, cube):
                m, info = screen_cube(vol[z0:z0 + cube, y:y + cube, x:x + cube])
                if info["ok"]:
                    kind = "kept"
                elif info["solid"] >= 0.01:
                    kind = "cortex"
                elif info["bright"] >= 1.0:
                    kind = "cement"
                else:
                    kind = "other"
                tiles.append((y, x, kind, m, info))
        score = (len({t[2] for t in tiles}), sum(t[2] == "kept" for t in tiles))   # show every outcome
        if best is None or score > best[0]:
            best = (score, z0, tiles)
    _, z0, tiles = best
    zc = z0 + cube // 2
    kept = [t for t in tiles if t[2] == "kept"]
    y, x, _, m, info = kept[len(kept) // 2]
    g = vol[z0:z0 + cube, y:y + cube, x:x + cube]
    th = measure_thickness(m, VOX, True)
    sp = measure_thickness(m, VOX, False)

    fig, ax = plt.subplots(1, 5, figsize=(19, 4.3), gridspec_kw={"width_ratios": [1.25, 1, 1, 1.12, 1.12]})
    sl = vol[zc]
    ax[0].imshow(sl, cmap="gray", origin="lower", vmin=np.percentile(sl, 1), vmax=np.percentile(sl, 99.5))
    col = {"kept": BLUE, "cortex": GREY, "cement": ORANGE, "other": "white"}
    for (ty, tx, kind, _, _) in tiles:
        ax[0].add_patch(patches.Rectangle((tx, ty), cube, cube, fill=False, ec=col[kind], lw=2,
                                          ls="-" if kind == "kept" else "--"))
    ax[0].add_patch(patches.Rectangle((x, y), cube, cube, fill=False, ec="yellow", lw=2.5))
    _scalebar(ax[0], 1000 / VOX, nx)
    hand = [patches.Patch(fc="none", ec=BLUE, lw=2, label="kept"),
            patches.Patch(fc="none", ec=GREY, lw=2, ls="--", label="solid bone (cortex)"),
            patches.Patch(fc="none", ec=ORANGE, lw=2, ls="--", label="brighter than bone (cement)")]
    if any(t[2] == "other" for t in tiles):
        hand.append(patches.Patch(fc="none", ec="black", lw=1, ls="--", label="other"))
    ax[0].legend(handles=hand, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=len(hand), fontsize=9)
    ax[0].set_title(f"scan tiled into {cube}³ cubes", loc="left")
    gs = g[cube // 2]
    ax[1].imshow(gs, cmap="gray", origin="lower")
    _scalebar(ax[1], 1000 / VOX, cube)
    ax[1].set_title("one kept cube (yellow)", loc="left")
    ax[2].imshow(m[cube // 2], cmap="gray", origin="lower")
    ax[2].set_title("Gaussian σ = 0.8 voxel, Otsu", loc="left")
    for a_, d, phase, cm, t in ((ax[3], th, m, "viridis", "bone thickness"),
                                (ax[4], sp, 1 - m, "magma", "marrow thickness")):
        im_ = np.where(phase[cube // 2] > 0, d["map"][cube // 2], np.nan)
        h = a_.imshow(im_, cmap=cm, origin="lower", vmin=0)
        cb = fig.colorbar(h, ax=a_, fraction=0.046, pad=0.03)
        cb.set_label("µm", labelpad=2)
        a_.set_title(f"{t}, mean {d['mean']:.0f} µm", loc="left")
    for a_, l in zip(ax, "abcde"):
        _clean(a_)
        _letter(a_, l)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(out / "fig02.png")
    plt.close(fig)
    print(f"fig02: {len(kept)} of {len(tiles)} cubes kept in this layer; Tb.Th {th['mean']:.0f} µm, "
          f"Tb.Sp {sp['mean']:.0f} µm; cube at z={z0}, y={y}, x={x}")


# ── Fig. 3: generator steps ─────────────────────────────────────────────────
def _scale(method, bvtv, tbth):
    from trabecular import generator_comparison as gc
    cal = json.loads((GC / "calibration.json").read_text())[method]
    cal = {k: np.asarray(v) if k in ("bvtv", "scales", "tbth_um") else v for k, v in cal.items()}
    return gc.scale_for(cal, bvtv, tbth)


def fig03(out: Path, bvtv=0.41, tbth=226.0, side=96, seed=0):
    from trabecular.fe.coupling import generate_bone_volume
    from trabecular import generator_comparison as gc
    apply()
    kw = dict(nx=side, ny=side, nz=side, target_bvtv=bvtv, seed=seed, verbose=False, measure=False)
    iso = generate_bone_volume(base_sigma=_scale("ours_c1", bvtv, tbth), close_iters=1, **kw)
    ani = generate_bone_volume(base_sigma=_scale("ours_aniso", bvtv, tbth), close_iters=1, aniso_ratio=2.0, **kw)
    per = generate_bone_volume(base_sigma=_scale("ours_perf15", bvtv, tbth), close_iters=1, aniso_ratio=2.0,
                               perforation=0.15, smoothing=0.8, **kw)
    c = side // 2
    f = np.asarray(iso["field"])[:, c, :]
    w = float(iso["calibration"]["wall_thickness"])

    def stats(v):
        r = gc.measure(np.asarray(v["bone_mask"]).astype(bool), VOX, fe=False)
        return float(r["DA"]), float(r["ConnD_per_mm3"])

    fig, ax = plt.subplots(1, 6, figsize=(19, 3.9))
    lim = np.nanpercentile(np.abs(f), 99)
    ax[0].imshow(f, cmap="RdBu_r", origin="lower", vmin=-lim, vmax=lim)
    ax[0].set_title("warped Gaussian field $f$", loc="left")
    ax[1].imshow(np.abs(f), cmap="gray", origin="lower")
    ax[1].contour(f, levels=[0], colors=BLUE, linewidths=1.2)
    ax[1].set_title("zero-crossings of $f$", loc="left")
    ax[2].imshow((np.abs(f) < w).astype(float), cmap="gray", origin="lower")
    ax[2].set_title("walls $|f| < w$", loc="left")
    for a_, v, t in ((ax[3], iso, "calibrated, isotropic ($a$ = 1)"),
                     (ax[4], ani, "stretched along $z$ ($a$ = 2)"),
                     (ax[5], per, "perforated ($a$ = 2, $p$ = 0.15)")):
        a_.imshow(np.asarray(v["bone_mask"])[:, c, :], cmap="gray", origin="lower", interpolation="nearest")
        a_.set_title(t, loc="left")
        da, cd = stats(v)
        a_.text(0.5, -0.07, f"DA {da:.2f} · Conn.D {cd:.1f} mm$^{{-3}}$", transform=a_.transAxes, ha="center", va="top")
    ax[0].annotate("", xy=(-0.12, 0.95), xytext=(-0.12, 0.05), xycoords="axes fraction",
                   arrowprops=dict(arrowstyle="->", color=GREY))
    ax[0].text(-0.17, 0.5, "$z$ (load)", transform=ax[0].transAxes, rotation=90, va="center", color=GREY)
    for a_, l in zip(ax, "abcdef"):
        _clean(a_)
        _letter(a_, l)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out / "fig03.png")
    plt.close(fig)


# ── Fig. 4: boundary conditions and an example solution ─────────────────────
def _cube(ax, x0, y0, s=1.0, d=0.35):
    front = patches.Rectangle((x0, y0), s, s, fc="#E8F0FA", ec="#222222", lw=1.5)
    top = patches.Polygon([(x0, y0 + s), (x0 + d, y0 + s + d), (x0 + s + d, y0 + s + d), (x0 + s, y0 + s)],
                          fc="#D5E2F2", ec="#222222", lw=1.5)
    side = patches.Polygon([(x0 + s, y0), (x0 + s + d, y0 + d), (x0 + s + d, y0 + s + d), (x0 + s, y0 + s)],
                           fc="#C3D4EA", ec="#222222", lw=1.5)
    for p in (front, top, side):
        ax.add_patch(p)


def _bc_panel(ax, kind):
    _cube(ax, 0.3, 0.45)
    if kind in ("voxel", "tet"):
        for xx in (0.5, 0.8, 1.1):
            ax.annotate("", xy=(xx + 0.1, 1.62), xytext=(xx + 0.1, 2.05),
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2))
        ax.text(0.95, 2.15, r"$u_z = -\varepsilon_0 H$", ha="center", fontsize=11)
    else:
        arc = patches.FancyArrowPatch((0.45, 1.78), (1.45, 1.78), connectionstyle="arc3,rad=0.25",
                                      arrowstyle="-|>", mutation_scale=15, color=ORANGE, lw=2)
        ax.add_patch(arc)
        ax.text(0.95, 2.15, r"rotation $\theta$ about $z$", ha="center", fontsize=11)
    if kind == "voxel":
        for xx in (0.45, 0.8, 1.15):
            ax.add_patch(patches.Circle((xx, 0.37), 0.075, fc="white", ec="#222222", lw=1.3))
        ax.plot([0.2, 1.5], [0.28, 0.28], color="#222222", lw=1.5)
        ax.text(0.85, 0.08, r"$u_z = 0$, free to slide", ha="center", color=GREY)
        ax.text(-0.35, 1.55, "top face slides\n(frictionless)", color=GREY, fontsize=10)
    else:
        ax.add_patch(patches.Rectangle((0.15, 0.25), 1.5, 0.2, fc="white", ec="#222222", hatch="////", lw=1.3))
        ax.text(0.9, 0.05, r"$\mathbf{u} = 0$ (clamped)", ha="center", color=GREY)
        if kind == "tet":
            ax.text(-0.35, 1.55, "top face clamped\nin $x$ and $y$", color=GREY, fontsize=10)
    ax.set_xlim(-0.4, 1.9); ax.set_ylim(-0.05, 2.4); ax.set_aspect("equal")
    _clean(ax)


def fig04(out: Path):
    from trabecular.fe.coupling import generate_bone_volume, run_fe_analysis
    from trabecular.fe.common import strain_to_voxels
    apply()
    vol = generate_bone_volume(nx=96, ny=96, nz=64, target_bvtv=0.35, seed=11, close_iters=1,
                               aniso_ratio=2.0, perforation=0.15, verbose=False, measure=False)
    m = np.asarray(vol["bone_mask"]).astype(np.uint8)
    fe = run_fe_analysis(m, VOX / 1000, load_type="compression", applied_strain=0.01, verbose=False)
    sv = strain_to_voxels(fe["strain_field"], m.shape, VOX / 1000, "eps_von_mises").astype(np.float32)
    fig = plt.figure(figsize=(19, 4.6))
    gsp = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.25])
    titles = ("compression, voxel solver", "compression, tetrahedral solver", "torsion")
    for j, (k, t) in enumerate(zip(("voxel", "tet", "torsion"), titles)):
        a_ = fig.add_subplot(gsp[0, j])
        _bc_panel(a_, k)
        a_.set_title(t, loc="left")
        _letter(a_, "abc"[j], x=0.0)
    a_ = fig.add_subplot(gsp[0, 3])
    sl = np.where(m[:, :, m.shape[2] // 2] > 0, sv[:, :, m.shape[2] // 2] * 100, np.nan)
    h = a_.imshow(sl, cmap="inferno", origin="lower", vmin=0, vmax=np.nanpercentile(sl, 99))
    fig.colorbar(h, ax=a_, fraction=0.046, pad=0.03, label="von Mises strain (%)")
    a_.set_title(f"$E_{{app}}$ = {fe['apparent_modulus'] / 1000:.1f} GPa", loc="left")
    _clean(a_)
    _letter(a_, "d")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(out / "fig04.png")
    plt.close(fig)
    print(f"fig04: E_app {fe['apparent_modulus']:.0f} MPa")


# ── Fig. 5: the DVC method ──────────────────────────────────────────────────
def fig05(scan: Path, out: Path, b=24, s=12, shift=(1.4, -0.6)):
    from scipy.ndimage import shift as nd_shift, spline_filter
    from skimage.registration import phase_cross_correlation
    from trabecular.dvc import _refine_translation, normalised_median_test
    apply()
    vol = read_scan(scan)
    nz, ny, nx = vol.shape
    R = 120                                          # region shown in (a)
    z0, y0, x0 = nz // 2 - b, ny // 2 - R // 2, nx // 2 - R // 2
    region = vol[z0:z0 + 2 * b, y0:y0 + R, x0:x0 + R].astype(float)
    region = (region - region.mean()) / region.std()
    true = np.array([0.0, shift[0], shift[1]])       # (z, y, x) in voxels
    moved = nd_shift(region, true, order=3, mode="nearest")
    c = np.array(region.shape) // 2
    sl = tuple(slice(ci - b // 2, ci + b // 2) for ci in c)
    rb, db = region[sl], moved[sl]
    # (b) whole-voxel correlation surface, and the estimate upsampled to 1/20 voxel
    F = np.fft.fftn(rb) * np.conj(np.fft.fftn(db))
    surf = np.real(np.fft.ifftn(F / np.maximum(np.abs(F), 1e-12)))
    surf = np.fft.fftshift(surf)[b // 2]
    surf = np.roll(surf[::-1, ::-1], 1, axis=(0, 1))   # axes as displacement (phase correlation returns minus it)
    est20 = -np.asarray(phase_cross_correlation(rb, db, upsample_factor=20)[0], float)
    est1 = -np.asarray(phase_cross_correlation(rb, db, upsample_factor=1)[0], float)
    # (c) Gauss-Newton error per iteration, from the upsampled estimate
    coeffs = spline_filter(moved, order=3, mode="nearest")
    errs = [float(np.linalg.norm(est20 - true))]
    for k in range(1, 7):
        d = _refine_translation(rb, coeffs, sl, est20, iters=k, tol=0.0)
        errs.append(float(np.linalg.norm(np.asarray(d) - true)))
    # (d) normalised median test on a smooth field with one bad vector
    yy, xx = np.mgrid[0:6, 0:6].astype(float)
    U = np.zeros((3, 3, 6, 6))
    U[1] = 0.4 * np.sin(xx / 3) + 0.1 * yy
    U[2] = 0.5 * np.cos(yy / 4) - 0.05 * xx
    bad = U.copy()
    bad[1, 1, 3, 3] -= 1.2; bad[2, 1, 3, 3] -= 0.9
    fixed = normalised_median_test(bad)

    fig, ax = plt.subplots(1, 5, figsize=(20, 4.3))
    ax[0].imshow(region[b], cmap="gray", origin="lower")
    cs = np.arange(b // 2, R - b // 2 + 1, s)
    gx, gy = np.meshgrid(cs, cs)
    ax[0].plot(gx, gy, ".", color=ORANGE, ms=5)
    for k, ls in ((0, "-"), (1, "--")):
        ax[0].add_patch(patches.Rectangle((R // 2 - b // 2 + k * s, R // 2 - b // 2), b, b, fill=False,
                                          ec=BLUE, lw=2, ls=ls))
    ax[0].set_title(f"sub-volumes $b$ = {b}, spacing $s$ = {s}", loc="left")
    _clean(ax[0])
    e = b // 2
    h = ax[1].imshow(surf, cmap="viridis", origin="lower", extent=[-e - .5, e - .5, -e - .5, e - .5])
    ax[1].plot(true[2], true[1], "+", color="white", ms=14, mew=2.5, label="true shift")
    ax[1].plot(est20[2], est20[1], "x", color=ORANGE, ms=10, mew=2.5, label="upsampled peak")
    ax[1].set_xlim(-6, 6); ax[1].set_ylim(-6, 6)
    ax[1].set_xlabel("$x$ shift (voxels)"); ax[1].set_ylabel("$y$ shift (voxels)")
    ax[1].legend(loc="lower left", fontsize=9, frameon=True)
    ax[1].set_title("phase correlation (whole-voxel grid)", loc="left")
    ax[2].semilogy(range(len(errs)), np.maximum(errs, 1e-5), "o-", color=BLUE)
    ax[2].set_xlabel("Gauss–Newton iteration")
    ax[2].set_ylabel("error of the shift (voxel)")
    ax[2].set_title(f"refinement: {errs[0]:.2f} → {errs[-1]:.3f} voxel", loc="left")
    ax[2].grid(alpha=0.3)
    Y, X = np.mgrid[0:6, 0:6]
    ax[3].quiver(X, Y, bad[2, 1], bad[1, 1], color=GREY, scale=8, width=0.006)
    ax[3].quiver([3], [3], [bad[2, 1, 3, 3]], [bad[1, 1, 3, 3]], color=ORANGE, scale=8, width=0.01)
    ax[3].quiver([3], [3], [fixed[2, 1, 3, 3]], [fixed[1, 1, 3, 3]], color=BLUE, scale=8, width=0.01)
    ax[3].set_xlim(-0.7, 5.7); ax[3].set_ylim(-0.7, 5.7); ax[3].set_aspect("equal")
    ax[3].set_title("median test: bad vector (orange)\nreplaced (blue)", loc="left")
    _clean(ax[3])
    a_ = ax[4]
    for k, xs in enumerate((0.05, 0.4, 0.75)):
        a_.add_patch(patches.Rectangle((xs, 0.35), 0.22, 0.22, fc="#E8F0FA", ec=BLUE if k != 1 else "#222222",
                                       lw=1.5, ls="--" if k == 1 else "-"))
        a_.plot(xs + 0.11, 0.46, "o", color=ORANGE if k == 1 else "#222222", ms=7)
    a_.annotate("", xy=(0.86, 0.68), xytext=(0.16, 0.68), arrowprops=dict(arrowstyle="<->", color="#222222"))
    a_.text(0.51, 0.71, "$2s$", ha="center")
    a_.text(0.51, 0.2, r"$\varepsilon = [u(x+s) - u(x-s)]\,/\,2s$", ha="center", fontsize=11)
    a_.set_xlim(0, 1.02); a_.set_ylim(0.1, 0.85)
    a_.set_title("strain from neighbouring\nsub-volumes", loc="left")
    _clean(a_)
    for a_, l, n_ in zip(ax, "abcde", (1, 1, 1, 2, 2)):
        _letter(a_, l, x=-0.02 if l in "ade" else -0.2, lines=n_)
    fig.tight_layout(w_pad=1.8)
    fig.savefig(out / "fig05.png")
    plt.close(fig)
    print(f"fig05: whole-voxel peak {est1[1:]}, upsampled {np.round(est20[1:], 3)}, "
          f"errors {[round(e_, 4) for e_ in errs]}")


# ── Fig. 6: the quantum bridge ──────────────────────────────────────────────
def fig06(out: Path, n=12, side=64):
    from trabecular import bridge as B
    from trabecular import datasets as D
    apply()
    cache = out / "fig06_samples.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        X, y, sample = z["X"], z["y"], z["sample"]
    else:
        spec = D.DatasetSpec(groups=[D.Group("low_bvtv", n, (0.20, 0.28), (140, 180)),
                                     D.Group("high_bvtv", n, (0.36, 0.45), (190, 230))],
                             shape_zyx=(side,) * 3, seed=3)
        S = D.generate_dataset(spec, measure=True)
        y = np.array([0 if s_["group"] == "low_bvtv" else 1 for s_ in S])
        X = np.array([[s_["morphometrics"][k] for k in B.MORPH_FEATURES] for s_ in S])
        sample = np.asarray(S[0]["mask"])[:, side // 2, :]
        np.savez_compressed(cache, X=X, y=y, sample=sample)
    Xs = B.standardise(X)[0]
    Z2, info2 = B.reduce(X, "pca", 2)
    Z4, _ = B.reduce(X, "pca", 4)
    E, _ = B.encode(Z4, "angle")
    i0 = 0
    fig = plt.figure(figsize=(20, 5.2))
    gsp = fig.add_gridspec(1, 5, width_ratios=[0.9, 1.1, 1.2, 1.3, 0.9])
    a0 = fig.add_subplot(gsp[0, 0])
    a0.imshow(sample, cmap="gray", origin="lower", interpolation="nearest")
    a0.set_title(f"one sample ({side}³, low BV/TV)", loc="left")
    _clean(a0)
    a1 = fig.add_subplot(gsp[0, 1])
    v = np.asarray(Xs)[i0]
    names = [FEATURE_LABELS[k] for k in B.MORPH_FEATURES]
    a1.barh(np.arange(len(v))[::-1], v, color=GREY)
    a1.set_yticks(np.arange(len(v))[::-1], names)
    a1.axvline(0, color="#222222", lw=0.8)
    a1.set_xlabel("standardised value")
    a1.set_title("its morphometric features", loc="left")
    a2 = fig.add_subplot(gsp[0, 2])
    ev = info2["explained_variance_ratio"]
    for g_, col, lab in ((0, BLUE, "low BV/TV"), (1, ORANGE, "high BV/TV")):
        a2.scatter(Z2[y == g_, 0], Z2[y == g_, 1], color=col, s=30, label=lab)
    a2.scatter([Z2[i0, 0]], [Z2[i0, 1]], s=260, facecolor="none", edgecolor="#222222", lw=1.8)
    a2.annotate("this sample", (Z2[i0, 0], Z2[i0, 1]), xytext=(12, -16), textcoords="offset points")
    a2.set_xlabel(f"PC 1 ({ev[0] * 100:.0f}%)"); a2.set_ylabel(f"PC 2 ({ev[1] * 100:.0f}%)")
    a2.legend(loc="best")
    a2.set_title(f"PCA, {n} + {n} samples", loc="left")
    a3 = fig.add_subplot(gsp[0, 3])
    for q in range(4):
        yq = 3 - q
        a3.plot([0.05, 0.95], [yq, yq], color="#222222", lw=1.2, zorder=1)
        a3.text(0.0, yq, rf"$q_{q}\ |0\rangle$", ha="right", va="center", fontsize=11)
        a3.add_patch(patches.Rectangle((0.2, yq - 0.3), 0.3, 0.6, fc="#E8F0FA", ec=BLUE, lw=1.5, zorder=2))
        a3.text(0.35, yq, rf"$R_Y({E[i0, q]:.2f})$", ha="center", va="center", fontsize=11, zorder=3)
    a3.add_patch(patches.Rectangle((0.6, -0.4), 0.25, 3.8, fc="white", ec=GREY, ls="--", lw=1.3, zorder=2))
    a3.text(0.725, -0.75, "kernel or model", ha="center", color=GREY)
    a3.set_xlim(-0.2, 1.0); a3.set_ylim(-1.0, 3.6)
    a3.set_title(r"angle encoding: $\theta = \pi (z - z_{min}) / (z_{max} - z_{min})$", loc="left")
    _clean(a3)
    a4 = fig.add_subplot(gsp[0, 4])
    files = ["features.csv", "reduced.csv / .npy", "encoded.csv / .npy", "labels.csv", "manifest.json",
             "loader_qiskit.py", "loader_pennylane.py"]
    for k, f_ in enumerate(files):
        a4.text(0.02, 0.92 - k * 0.13, "▢ " + f_, transform=a4.transAxes, fontsize=11, va="top")
    a4.set_title("export (ZIP)", loc="left")
    _clean(a4)
    for a_, l in zip((a0, a1, a2, a3, a4), "abcde"):
        _letter(a_, l, x=-0.02 if l in "ade" else -0.3)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(out / "fig06.png")
    plt.close(fig)
    print(f"fig06: PCA {ev[0] * 100:.0f}% + {ev[1] * 100:.0f}%; angles {np.round(E[i0], 2)}")


# ── Fig. 9: generator benchmark ─────────────────────────────────────────────
def _real_cubes():
    z = np.load(GC / "real_cubes_packed.npz")
    shape = tuple(int(v) for v in z["shape"])
    return np.unpackbits(z["bits"])[:int(np.prod(shape))].reshape(shape)


def _bars(ax, O, fs=10):
    order = sorted(O, key=lambda m: O[m]["mean_abs_smd"])[::-1]
    col = lambda m: "#222222" if m == "real_other" else ((BLUE if m != "ours_c1" and m != "ours" else LIGHT)
                                                         if m.startswith("ours") else "#C8C6BF")
    v = [O[m]["mean_abs_smd"] for m in order]
    ax.barh(range(len(order)), v, color=[col(m) for m in order], height=0.65)
    ax.set_yticks(range(len(order)), [NAMES.get(m, m) for m in order], fontsize=fs)
    for k, val in enumerate(v):
        ax.text(val + 0.05, k, f"{val:.2f}", va="center", fontsize=fs - 1)
    ax.set_xlabel("mean |SMD| from real bone (lower is closer)")
    ax.set_xlim(0, max(v) * 1.12)
    return order


def fig09(out: Path):
    apply()
    S = json.loads((GC / "summary.json").read_text())
    real = _real_cubes()[0]
    ex = [("real bone", real), ("perforated preset", np.load(GC / "example_ours_perf15_0.npy")),
          ("isotropic", np.load(GC / "example_ours_c1_0.npy")), ("Voronoi rods", np.load(GC / "example_voronoi_rods_0.npy"))]
    fig = plt.figure(figsize=(13, 9.5))
    gsp = fig.add_gridspec(2, 4, height_ratios=[1, 1.6], hspace=0.35)
    for j, (t, v) in enumerate(ex):
        a_ = fig.add_subplot(gsp[0, j])
        a_.imshow(np.asarray(v)[:, v.shape[1] // 2], cmap="gray", origin="lower", interpolation="nearest")
        a_.set_title(t)
        _clean(a_)
        if j == 0:
            panel(a_, "a", x=-0.12, y=1.06)
            a_.annotate("", xy=(-0.06, 0.95), xytext=(-0.06, 0.05), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="->", color=GREY))
            a_.text(-0.17, 0.5, "loading axis", transform=a_.transAxes, rotation=90, va="center", color=GREY)
    a_ = fig.add_subplot(gsp[1, :])
    _bars(a_, S["overall"], fs=10.5)
    hand = [patches.Patch(color=BLUE, label="this work, anisotropic"), patches.Patch(color=LIGHT, label="this work, isotropic"),
            patches.Patch(color="#C8C6BF", label="published generators"), patches.Patch(color="#222222", label="real bone (floor)")]
    a_.legend(handles=hand, loc="center right")
    panel(a_, "b", x=-0.36, y=1.02)
    fig.savefig(out / "fig09.png")
    plt.close(fig)


# ── Fig. S3: two-point correlation ──────────────────────────────────────────
def figS3(out: Path):
    from trabecular import generator_comparison as gc
    apply()
    rows = [json.loads(l) for p in sorted(GC.glob("results_*.jsonl")) for l in open(p) if l.strip()]
    by = {}
    for r in rows:
        by.setdefault(r["source"], {})[r["cube"]] = r
    real = list(by.pop("real").values())
    methods = [m for m in gc.METHODS if m in by]
    cmap = plt.get_cmap("tab20")
    col = {m: cmap(i) for i, m in enumerate(methods)}
    col.update({"ours_perf15": BLUE, "ours_aniso": GREEN})
    r_mm = np.arange(len(real[0]["xi_z"])) * VOX / 1000.0
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for a_, key, t in ((axs[0], "xi_xy", "transverse plane"), (axs[1], "xi_z", "loading axis")):
        a_.plot(r_mm, np.mean([x[key] for x in real], axis=0), color="black", lw=2.6, label="real bone")
        for m in methods:
            a_.plot(r_mm, np.mean([x[key] for x in by[m].values()], axis=0), color=col[m],
                    lw=2.2 if m in ("ours_perf15", "ours_aniso") else 1.2, label=NAMES.get(m, m))
        a_.axhline(0, color="#999999", lw=0.6)
        a_.set_title(t, loc="left")
        a_.set_xlabel("distance $r$ (mm)")
    axs[0].set_ylabel(r"two-point correlation $\xi(r)$")
    axs[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=9.5)
    for a_, l in zip(axs, "ab"):
        _letter(a_, l, x=-0.12)
    fig.tight_layout()
    fig.savefig(out / "figS3.png")
    plt.close(fig)



# ── Supplementary: benchmark heat map and distributions ────────────────────
JUDGED_ORDER = ("TbSp_um", "TbN_per_mm", "BSBV_per_mm", "ConnD_per_mm3", "DA",
                "corr_len_xy_um", "corr_len_z_um", "E_z_rel", "E_x_rel")
JUDGED_LABELS = {"TbSp_um": "Tb.Sp", "TbN_per_mm": "Tb.N", "BSBV_per_mm": "BS/BV",
                 "ConnD_per_mm3": "Conn.D", "DA": "DA", "corr_len_xy_um": "corr. length\n(transverse)",
                 "corr_len_z_um": "corr. length\n(axial)", "E_z_rel": "$E_z/E_0$", "E_x_rel": "$E_x/E_0$"}
JUDGED_UNITS = {"TbSp_um": "Tb.Sp (µm)", "TbN_per_mm": "Tb.N (mm$^{-1}$)", "BSBV_per_mm": "BS/BV (mm$^{-1}$)",
                "ConnD_per_mm3": "Conn.D (mm$^{-3}$)", "DA": "DA", "corr_len_xy_um": "corr. length, transverse (µm)",
                "corr_len_z_um": "corr. length, axial (µm)", "E_z_rel": "axial modulus $E_z/E_0$",
                "E_x_rel": "transverse modulus $E_x/E_0$"}


def figS_smd(out: Path):
    """Standardised mean difference of every generator for every judged measure."""
    apply()
    S = json.loads((GC / "summary.json").read_text())
    srcs = sorted(S["overall"], key=lambda m: S["overall"][m]["mean_abs_smd"])
    M = np.array([[S["metrics"][m][k]["smd"] for k in JUDGED_ORDER] for m in srcs])
    lim = 4.0
    fig, ax = plt.subplots(figsize=(12, 7.2))
    im = ax.imshow(np.clip(M, -lim, lim), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=10,
                    color="white" if abs(M[i, j]) > 2.5 else "black")
    ax.set_xticks(range(len(JUDGED_ORDER)), [JUDGED_LABELS[k] for k in JUDGED_ORDER])
    ax.set_yticks(range(len(srcs)), [NAMES.get(m, m) for m in srcs])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("SMD from real bone (real SDs; clipped at ±4)")
    fig.savefig(out / "figS_smd.png")
    plt.close(fig)


def figS_distributions(out: Path):
    """Distribution of each judged measure over the 44 cubes, real bone and every generator."""
    apply()
    rows = [json.loads(l) for p in sorted(GC.glob("results_*.jsonl")) for l in open(p) if l.strip()]
    by = {}
    for r in rows:
        by.setdefault(r["source"], {})[r["cube"]] = r
    S = json.loads((GC / "summary.json").read_text())
    order = ["real"] + [m for m in sorted(S["overall"], key=lambda m: S["overall"][m]["mean_abs_smd"])
                        if m in by and m != "real_other"]
    names = ["Real bone"] + [NAMES.get(m, m) for m in order[1:]]
    col = lambda m: "#222222" if m == "real" else ((BLUE if m not in ("ours", "ours_c1") else LIGHT)
                                                   if m.startswith("ours") else "#C8C6BF")
    fig, axs = plt.subplots(3, 3, figsize=(15, 13), sharey=True)
    for a_, k, l in zip(axs.ravel(), JUDGED_ORDER, "abcdefghi"):
        data = [[r[k] for r in by[m].values()] for m in order]
        bp = a_.boxplot(data, orientation="horizontal", widths=0.6, patch_artist=True, showfliers=False,
                        medianprops=dict(color="white", lw=1.5))
        for patch, m in zip(bp["boxes"], order):
            patch.set_facecolor(col(m)); patch.set_edgecolor(col(m))
        a_.axvline(np.median(data[0]), color="#222222", lw=0.8, ls=":")
        a_.set_xlabel(JUDGED_UNITS[k])
        panel(a_, l, x=-0.08 if a_ not in axs[:, 0] else -0.9, y=1.02)
    axs[0, 0].set_yticks(range(1, len(order) + 1), names)
    axs[0, 0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out / "figS_distributions.png")
    plt.close(fig)

# ── Fig. 17: run time and memory (data of Table 12) ─────────────────────────
# Laptop values are the means of the laptop runs reported in Table 12; the
# cloud values come from output/runtime_scaling (two cores, 7 GB).
TABLE12 = {
    "voxels_M": [0.26, 0.88, 2.1, 7.1],
    "cloud": {"generation": [0.5, 1.0, 3.0, 10.8], "morphometrics": [3.6, 13.7, 34.9, 118.4],
              "voxel micro-FE": [64, 125, None, None], "DVC": [0.3, 2.4, 7.6, 36.9]},
    "laptop": {"generation": [1.0, 2.7, 7.6, 16.8], "morphometrics": [8.0, 25.1, 71.8, 192.7],
               "voxel micro-FE": [65, 138, 270, 1258], "tetrahedral micro-FE": [41, 139, 376, None],
               "DVC": [0.8, 5.5, 16.0, 91.2]},
    "mem_bone_voxels_M": [0.0906, 0.306, 0.734, 2.47],
    "mem_voxel_GB": [1.0, 5.4, 13.1, 24.8], "mem_tet_GB": [0.8, 3.5, 8.2, None],
}


def fig17(out: Path):
    apply()
    T = TABLE12
    colors = {"generation": GREEN, "morphometrics": "#E0A12E", "voxel micro-FE": BLUE,
              "tetrahedral micro-FE": "#6D4BC3", "DVC": ORANGE}
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.9))
    for a_, key, t in ((ax[0], "laptop", "laptop (14 cores, 32 GB)"), (ax[1], "cloud", "cloud computer (2 cores, 7 GB)")):
        for step, vals in T[key].items():
            xs = [x for x, v in zip(T["voxels_M"], vals) if v is not None]
            vs = [v for v in vals if v is not None]
            a_.loglog(xs, vs, "o-", color=colors[step], label=step)
        a_.set_xlabel("volume (million voxels)")
        a_.set_ylabel("run time (s)")
        a_.set_title(t, loc="left")
        a_.grid(alpha=0.3, which="major")
    ax[0].legend(loc="upper left", fontsize=9.5)
    ax[1].text(0.35, 0.86, "voxel micro-FE out of\nmemory at 128³ and above", transform=ax[1].transAxes, fontsize=9.5)
    bx = T["mem_bone_voxels_M"]
    ax[2].semilogx(bx, T["mem_voxel_GB"], "o-", color=BLUE, label="voxel micro-FE")
    ax[2].semilogx([x for x, v in zip(bx, T["mem_tet_GB"]) if v], [v for v in T["mem_tet_GB"] if v], "o-",
                   color="#6D4BC3", label="tetrahedral micro-FE")
    ax[2].axhline(32, color=GREY, ls="--", lw=1); ax[2].text(bx[0], 32.6, "laptop memory (32 GB)", color=GREY, fontsize=9)
    ax[2].axhline(7, color=GREY, ls=":", lw=1); ax[2].text(bx[0], 7.6, "cloud computer (7 GB)", color=GREY, fontsize=9)
    ax[2].set_xlabel("bone voxels (million)")
    ax[2].set_ylabel("peak memory (GB)")
    ax[2].set_title("peak memory of micro-FE (laptop)", loc="left")
    ax[2].legend(loc="center left")
    for a_, l in zip(ax, "abc"):
        panel(a_, l, x=-0.2)
    fig.tight_layout(w_pad=2)
    fig.savefig(out / "fig17.png")
    plt.close(fig)


# ── Fig. 1: data panels (the workflow is drawn separately) ──────────────────
def fig01(out: Path, workflow: Path | None = None):
    from paper_figures import interp
    apply()
    S = json.loads((GC / "summary.json").read_text())
    fig, ax = plt.subplots(1, 4, figsize=(21, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0, 1.0]})
    _bars(ax[0], S["overall"], fs=9)
    ax[0].set_title("generator benchmark: 44 cubes,\nnine measures not used in calibration", loc="left")
    # (c) real against the perforated preset
    M = S["metrics"]
    real = _real_cubes()[0]
    syn = np.load(GC / "example_ours_perf15_0.npy")
    ax[1].imshow(np.hstack([real[:, real.shape[1] // 2], np.ones((real.shape[0], 6)),
                            np.asarray(syn)[:, syn.shape[1] // 2]]), cmap="gray", origin="lower",
                 interpolation="nearest")
    ax[1].text(0.25, 1.02, "real", transform=ax[1].transAxes, ha="center")
    ax[1].text(0.75, 1.02, "perforated preset", transform=ax[1].transAxes, ha="center", color=BLUE)
    g = lambda k, w: M["ours_perf15"][k][w]
    ax[1].text(0.5, -0.06, f"BV/TV {g('BVTV', 'real_mean'):.2f} / {g('BVTV', 'mean'):.2f}   "
               f"DA {g('DA', 'real_mean'):.2f} / {g('DA', 'mean'):.2f}\n"
               f"Conn.D {g('ConnD_per_mm3', 'real_mean'):.1f} / {g('ConnD_per_mm3', 'mean'):.1f} mm$^{{-3}}$ (real / synthetic)",
               transform=ax[1].transAxes, ha="center", va="top", fontsize=10)
    _clean(ax[1])
    # (d) DVC against BoneDVC, loaded vertebra
    dd = ROOT / "output" / "porcine_case"
    res = json.loads((dd / "results.json").read_text())
    vox = float(res["voxel_um"])
    d = np.load(dd / "dvc_fields.npz")
    p, ub = d["bonedvc_pts"], d["bonedvc_u_um"]
    mb = interp(d["u_bridge"], [d["axes_bridge_z"], d["axes_bridge_y"], d["axes_bridge_x"]], p) * vox
    ms = interp(d["u_spam"], [d["axes_spam_z"], d["axes_spam_y"], d["axes_spam_x"]], p) * vox
    for k, mk in enumerate(("o", "s", "^")):
        c0 = np.nanmean(ub[:, k])
        ax[2].scatter(ub[:, k] - c0, mb[:, k] - c0, s=12, color=BLUE, marker=mk)
        ax[2].scatter(ub[:, k] - c0, ms[:, k] - c0, s=12, color=ORANGE, marker=mk, alpha=0.7)
    lim = np.nanmax(np.abs(ub - np.nanmean(ub, axis=0))) * 1.1
    ax[2].plot([-lim, lim], [-lim, lim], color=GREY, lw=0.8, ls="--")
    ax[2].set_xlabel("BoneDVC displacement (µm)"); ax[2].set_ylabel("measured displacement (µm)")
    ax[2].text(0.04, 0.92, "BRIDGE", color=BLUE, transform=ax[2].transAxes)
    ax[2].text(0.04, 0.84, "spam", color=ORANGE, transform=ax[2].transAxes)
    ax[2].text(0.96, 0.04, "$u_z$ ●  $u_y$ ■  $u_x$ ▲\n(about each mean)", transform=ax[2].transAxes,
               ha="right", fontsize=9, color=GREY)
    ax[2].set_title("DVC against published BoneDVC,\nloaded vertebra", loc="left")
    # (e) precision on repeated scans
    rows = list(csv.DictReader(open(ROOT / "output" / "dvc_zero_strain_spam" / "summary.csv")))
    sz = [float(r["size_mm"]) for r in rows]
    for who, col in (("bridge", BLUE), ("spam", ORANGE)):
        ax[3].errorbar(sz, [float(r[f"{who}_random_mean"]) for r in rows], yerr=[float(r[f"{who}_random_sd"]) for r in rows],
                       fmt="o-", color=col, capsize=3, label="BRIDGE" if who == "bridge" else "spam")
    ax[3].set_yscale("log")
    ax[3].set_xlabel("sub-volume size (mm)"); ax[3].set_ylabel("random strain error (µε)")
    ax[3].legend()
    ax[3].set_title("DVC precision,\n10 repeated scan pairs", loc="left")
    for a_, l, x in zip(ax, "bcde", (-0.62, -0.05, -0.25, -0.25)):
        panel(a_, l, x=x, y=1.1)
    fig.tight_layout(w_pad=2)
    fig.savefig(out / "fig01_data.png")
    plt.close(fig)
    if workflow and not Path(workflow).is_file():
        print(f"fig01: no workflow drawing at {workflow}; wrote the data panels only (fig01_data.png). "
              "Give the full path of your PNG, e.g. --workflow C:\\Users\\Isabella\\Desktop\\workflow.png")
        return
    if workflow:
        from PIL import Image
        top, bot = Image.open(workflow).convert("RGB"), Image.open(out / "fig01_data.png").convert("RGB")
        w = bot.width
        top = top.resize((w, int(top.height * w / top.width)))
        img = Image.new("RGB", (w, top.height + bot.height), "white")
        img.paste(top, (0, 0)); img.paste(bot, (0, top.height))
        img.save(out / "fig01.png", dpi=(300, 300))


# ── Graphical abstract ──────────────────────────────────────────────────────
def abstract(out: Path):
    apply()
    f = np.load(ROOT / "output" / "case_study" / "case_fields.npz")
    d = np.load(ROOT / "output" / "bridge_analysis_rev" / "fig14_data.npz")
    vox = float(f["voxel_um"])
    from scipy.ndimage import zoom
    k = f["u_true"].shape[2] // 2
    bone = f["mask_slice"] > 0
    full = lambda u: zoom(np.nan_to_num(u[0][:, k, :], nan=np.nanmean(u[0])), np.array(bone.shape) / u[0][:, k, :].shape, order=1)
    ut = np.where(bone, full(f["u_true"]) * vox, np.nan)      # displacement shown on the bone of the slice
    um = np.where(bone, full(f["u_dvc"]) * vox, np.nan)
    lo, hi = np.nanpercentile(ut, 1), np.nanpercentile(ut, 99)
    fig, ax = plt.subplots(1, 5, figsize=(20, 4.4))
    ax[0].imshow(f["scan_slice"], cmap="gray", origin="lower"); ax[0].set_title("micro-CT of bone")
    ax[1].imshow(f["syn_slice"], cmap="gray", origin="lower"); ax[1].set_title("matched synthetic bone")
    ax[2].imshow(ut, cmap="viridis", origin="lower", vmin=lo, vmax=hi); ax[2].set_title("micro-FE displacement")
    ax[3].imshow(um, cmap="viridis", origin="lower", vmin=lo, vmax=hi); ax[3].set_title("DVC displacement")
    Z, y = d["emb_morphometrics_pca"], d["y"]
    for g_, col, lab in ((0, BLUE, "low BV/TV"), (1, ORANGE, "high BV/TV")):
        ax[4].scatter(Z[y == g_, 0], Z[y == g_, 1], s=12, color=col)
        ax[4].text(np.median(Z[y == g_, 0]), Z[:, 1].max() * 1.05, lab, color=col, ha="center", fontsize=11)
    ax[4].set_title("data encoded for quantum models")
    for a_ in ax:
        _clean(a_)
    for j in range(4):
        fig.text((j + 1) / 5 - 0.004, 0.5, "→", fontsize=26, color=GREY, ha="center", va="center")
    fig.text(0.5, 0.02, "BRIDGE: micro-CT, synthetic bone, micro-FE, DVC and quantum data encoding, "
             "with a known answer at every step", ha="center", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=3)
    fig.savefig(out / "graphical_abstract.png")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", choices=["all", "fig01", "fig02", "fig03", "fig04", "fig05", "fig06", "fig09",
                                      "fig17", "figS3", "figS_smd", "figS_distributions", "abstract"])
    ap.add_argument("--scan", default=str(SCAN))
    ap.add_argument("--workflow", default=None, help="PNG of the workflow drawing for Fig. 1")
    ap.add_argument("--out", default=str(ROOT / "output" / "paper_figures"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = {"fig01": lambda: fig01(out, Path(a.workflow) if a.workflow else None),
            "fig02": lambda: fig02(Path(a.scan), out), "fig03": lambda: fig03(out),
            "fig04": lambda: fig04(out), "fig05": lambda: fig05(Path(a.scan), out),
            "fig06": lambda: fig06(out), "fig09": lambda: fig09(out), "fig17": lambda: fig17(out), "figS3": lambda: figS3(out), "figS_smd": lambda: figS_smd(out), "figS_distributions": lambda: figS_distributions(out),
            "abstract": lambda: abstract(out)}
    for name in (jobs if a.which == "all" else [a.which]):
        print(f"[{name}]", flush=True)
        jobs[name]()
    print(f"written to {out}")


if __name__ == "__main__":
    main()
