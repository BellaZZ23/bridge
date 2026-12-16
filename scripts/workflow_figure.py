"""
Fig. 1(a): the BRIDGE workflow, drawn as a flow chart.

    python scripts/workflow_figure.py
    python scripts/method_figures.py fig01 --workflow output/paper_figures/fig01_workflow.png

Data are shown as small images, processing steps as tall grey blocks, and the
known-answer checks as one bar along the bottom. The images are cut from the
paper's own figures (Fig. 2b and 2c, Fig. 4d, Fig. 15a-d), so run this after
method_figures.py and end_to_end_case.py have written them. The result,
fig01_workflow.png, is the drawing that method_figures.py fig01 --workflow
places above the data panels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

try:
    from paper_style import apply, ORANGE
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from paper_style import apply, ORANGE

ROOT = Path(__file__).resolve().parents[1]
W, H = 20.8, 7.6                                   # inches; width of the data panels
NAVY, LABEL, BLOCK, EDGE = "#1A3D8F", "#1F4E9C", "#EDEDED", "#1A3D8F"
PANEL, CHECK, CHECKLINE, PEACH = "#F2F2F2", "#D6E4EA", "#7FA7B0", "#FBE3CC"
FS = 15


def crop(path: Path, frac):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    return np.asarray(im.crop((int(frac[0] * w), int(frac[1] * h), int(frac[2] * w), int(frac[3] * h))))


def thumb(ax, img, xc, yc, wid, aspect=1.0, shadow=False):
    """Image of width wid (axes units) and height/width = aspect, centred at (xc, yc)."""
    hgt = wid * aspect * W / H
    x0, y0 = xc - wid / 2, yc - hgt / 2
    if shadow:                                     # a second image behind, as for a stack
        ax.add_patch(Rectangle((x0 + 0.006, y0 - 0.016), wid, hgt, fc="#BBBBBB", ec="#888888", lw=0.8, zorder=2))
    ax.imshow(img, extent=(x0, x0 + wid, y0, y0 + hgt), aspect="auto", zorder=3, interpolation="lanczos")
    ax.add_patch(Rectangle((x0, y0), wid, hgt, fill=False, lw=0.8, ec="#888888", zorder=4))
    return y0, y0 + hgt


def label(ax, x, y, text, size=FS, color=LABEL, **kw):
    ax.text(x, y, text, ha="center", va="top", fontsize=size, color=color, linespacing=1.2, **kw)


def block(ax, x0, x1, y0, y1, text):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.015",
                                fc=BLOCK, ec=EDGE, lw=1.4, zorder=2))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=FS + 1,
            color="#111111", linespacing=1.3, zorder=5)


def arrow(ax, pts, color=NAVY, lw=2.0, ls="-"):
    """Polyline through pts with an arrow head at the end."""
    xs, ys = zip(*pts)
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, zorder=1, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=20, lw=lw,
                                 color=color, linestyle=ls, zorder=1, shrinkA=0, shrinkB=1))


def circuit(ax, xc, yc, wid, hgt, n=4):
    """Encoded data: n qubit lines, each with one R_Y rotation."""
    ys = np.linspace(yc + hgt / 2, yc - hgt / 2, n)
    for i, y in enumerate(ys):
        ax.text(xc - wid / 2, y, r"$|0\rangle$", ha="right", va="center", fontsize=12, color="#333333")
        ax.plot([xc - wid / 2 + 0.003, xc + wid / 2], [y, y], color="#333333", lw=1.1, zorder=2)
        ax.add_patch(FancyBboxPatch((xc - 0.012, y - 0.022), 0.024, 0.044, boxstyle="round,pad=0,rounding_size=0.004",
                                    fc=PEACH, ec=ORANGE, lw=1.1, zorder=3))
        ax.text(xc, y, rf"$R_Y(\theta_{i + 1})$", ha="center", va="center", fontsize=9.5, zorder=4)


def main(out: Path, thumbs: Path):
    apply()
    f15 = thumbs / "fig15.png"
    if not f15.is_file():                               # name used by end_to_end_case.py
        f15 = thumbs / "fig15_case_study.png"
    scan = crop(f15, (0.111, 0.046, 0.231, 0.430))         # Fig. 15a, real scan
    synth = crop(f15, (0.448, 0.046, 0.568, 0.430))        # Fig. 15b, matched synthetic bone
    u_fe = crop(f15, (0.724, 0.046, 0.942, 0.430))         # Fig. 15c, micro-FE displacement
    u_dvc = crop(f15, (0.051, 0.554, 0.268, 0.937))        # Fig. 15d, DVC displacement
    mask = crop(thumbs / "fig02.png", (0.456, 0.24, 0.578, 0.82))   # Fig. 2c, segmented cube
    raw = crop(thumbs / "fig02.png", (0.275, 0.24, 0.375, 0.69))    # Fig. 2b, grey-level cube
    strain = crop(thumbs / "fig04.png", (0.70, 0.23, 0.945, 0.895))  # Fig. 4d, von Mises strain

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.004, 0.99, "(a)", fontsize=18, fontweight="bold", va="top")

    # inputs: micro-CT scans
    b, _ = thumb(ax, raw, 0.043, 0.57, 0.042, shadow=True)
    label(ax, 0.046, b - 0.03, "Micro-CT\nscans")
    arrow(ax, [(0.07, 0.56), (0.085, 0.56)], lw=2.0)
    ax.plot([0.085, 0.085], [0.25, 0.82], color=NAVY, lw=2.0, zorder=1)

    # shaded panel of prepared data
    ax.add_patch(Rectangle((0.10, 0.13), 0.225, 0.85, fc=PANEL, ec="none", zorder=0))
    arrow(ax, [(0.085, 0.82), (0.125, 0.82)])
    b, _ = thumb(ax, mask, 0.15, 0.82, 0.045)
    label(ax, 0.15, b - 0.015, "Real bone")
    arrow(ax, [(0.175, 0.82), (0.205, 0.82)])
    ax.add_patch(FancyBboxPatch((0.21, 0.73), 0.095, 0.18, boxstyle="round,pad=0,rounding_size=0.012",
                                fc=PEACH, ec=NAVY, lw=1.3, zorder=2))
    ax.text(0.2575, 0.82, "BV/TV  0.41\nTb.Th  226 µm\nDA  0.66\nConn.D  7.3 mm⁻³", ha="center",
            va="center", fontsize=12.5, linespacing=1.45, zorder=5, family="DejaVu Sans Mono")
    label(ax, 0.2575, 0.715, "Morphometrics")
    arrow(ax, [(0.2575, 0.665), (0.2575, 0.62)])
    ax.text(0.263, 0.643, "targets", ha="left", va="center", fontsize=12.5, color="#555555")
    b, _ = thumb(ax, synth, 0.2575, 0.495, 0.034, aspect=2.0)
    label(ax, 0.2575, b - 0.015, "Synthetic bone\n(matched or\nperforated preset)", size=13.5)
    arrow(ax, [(0.085, 0.25), (0.135, 0.25)])
    b, _ = thumb(ax, raw, 0.16, 0.26, 0.04, shadow=True)
    label(ax, 0.163, b - 0.03, "Scan pair\n(repeated or loaded)", size=13.5)

    # micro-FE and its outputs
    block(ax, 0.36, 0.435, 0.42, 0.96, "Micro-FE\n(voxel or\ntetrahedral)")
    arrow(ax, [(0.305, 0.82), (0.358, 0.82)])
    arrow(ax, [(0.276, 0.50), (0.335, 0.50), (0.335, 0.60), (0.358, 0.60)])
    arrow(ax, [(0.437, 0.84), (0.455, 0.84)])
    b, _ = thumb(ax, strain, 0.483, 0.84, 0.05, aspect=0.70)
    label(ax, 0.483, b - 0.012, "Strain", size=13.5)
    arrow(ax, [(0.437, 0.58), (0.455, 0.58)])
    b, _ = thumb(ax, u_fe, 0.483, 0.58, 0.05)
    label(ax, 0.483, b - 0.012, "Displacement", size=13.5)
    ax.text(0.483, 0.97, "Simulated", ha="center", va="top", fontsize=FS, color=LABEL)

    # DVC and its output
    block(ax, 0.545, 0.61, 0.14, 0.66, "DVC")
    arrow(ax, [(0.51, 0.58), (0.543, 0.58)])
    ax.text(0.527, 0.605, "known\nfield", ha="center", va="bottom", fontsize=12.5, color="#555555")
    arrow(ax, [(0.185, 0.25), (0.543, 0.25)])
    arrow(ax, [(0.612, 0.40), (0.635, 0.40)])
    b, t = thumb(ax, u_dvc, 0.663, 0.40, 0.05)
    label(ax, 0.663, b - 0.012, "Measured\ndisplacement\nand strain", size=13.5)

    # compare
    block(ax, 0.715, 0.78, 0.42, 0.96, "Compare\n(NCC,\nRMS)")
    arrow(ax, [(0.51, 0.84), (0.713, 0.84)])
    arrow(ax, [(0.663, t + 0.002), (0.663, 0.60), (0.713, 0.60)])

    # quantum bridge
    block(ax, 0.82, 0.885, 0.14, 0.66, "Quantum\nbridge\n(PCA or\nUMAP)")
    arrow(ax, [(0.69, 0.33), (0.818, 0.33)])
    ax.text(0.75, 0.315, "volumes and fields", ha="center", va="top", fontsize=12.5, color="#555555")
    arrow(ax, [(0.887, 0.40), (0.91, 0.40)])
    circuit(ax, 0.958, 0.40, 0.055, 0.19)
    label(ax, 0.958, 0.27, "Encoded\ndata")

    # reverse path
    ax.plot([0.958, 0.958, 0.02, 0.02], [0.20, 0.098, 0.098, 0.56], color=ORANGE, lw=1.6,
            ls=(0, (3, 2)), zorder=1)
    arrow(ax, [(0.02, 0.56), (0.024, 0.56)], color=ORANGE, lw=1.6)
    ax.text(0.6625, 0.104, "reverse path to an image", ha="center", va="bottom",
            fontsize=12.5, color=ORANGE)

    # known-answer checks
    ax.add_patch(FancyBboxPatch((0.10, 0.012), 0.875, 0.065, boxstyle="round,pad=0,rounding_size=0.01",
                                fc=CHECK, ec=NAVY, lw=1.2, zorder=2))
    ax.text(0.5375, 0.0445, "Known-answer checks at every step: exact FE solutions · BoneJ · known deformations · "
            "repeated scans · spam · BoneDVC", ha="center", va="center", fontsize=FS, zorder=5)
    for x, top in ((0.3975, 0.42), (0.5775, 0.14), (0.7475, 0.42), (0.8525, 0.14)):
        arrow(ax, [(x, top), (x, 0.079)], color=CHECKLINE, lw=1.8)

    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"fig01_workflow.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
    print("wrote", out / "fig01_workflow.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "output" / "paper_figures"))
    ap.add_argument("--thumbs", default=str(ROOT / "output" / "paper_figures"), help="folder with fig02.png, fig04.png and fig15.png")
    a = ap.parse_args()
    main(Path(a.out), Path(a.thumbs))
