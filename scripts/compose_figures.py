"""
Merge the paper's figures into the main and supplementary sets for a
Nature Communications submission (eight display items: seven figures and
Table 1).

    python scripts/compose_figures.py [--src output/paper_figures/overleaf] [--out output/paper_figures/nc]

--src is a folder holding the current figures under their Overleaf names
(fig01.png ... fig17.png, fig16a/b/c.png, figS3.png, figS4.png) and the two
benchmark figures made by method_figures.py (figS_smd.png,
figS_distributions.png). Panel letters are found in each source image by
matching the bold "(a)", "(b)", ... drawn by paper_style.panel, and are
renumbered so that each merged figure is lettered (a), (b), (c) ... in
reading order. A source figure without letters (Fig. 10) gets one. Nothing
is resized, so the type stays the same size in every part.

Main figures (new <- old):
  1 <- 1         2 <- 2 + 8        3 <- 3 + 10       4 <- 9
  5 <- 11 + 12 + 13                6 <- 15 + 16a + 16b + 16c
  7 <- 6 + 14
Supplementary figures (new <- old):
  S1 <- 4  S2 <- 5  S3 <- 7  S4 <- 17  S5 <- S1 (figS_smd)
  S6 <- S2 (figS_distributions)  S7 <- S3  S8 <- S4
"""
from __future__ import annotations

import argparse
import shutil
import string
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.feature import match_template

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts")]

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from paper_style import apply  # noqa: E402

GAP = 90          # white space between merged parts, pixels at 300 dpi
THRESHOLD = 0.8   # match score for a panel letter; the best letter wins at each place
MAX_PIXEL_DIFF = 40  # mean grey-level difference from the drawn letter (real letters: below 20)
_glyphs: dict[str, np.ndarray] = {}


def glyph(letter: str) -> np.ndarray:
    """The panel letter "(x)" exactly as paper_style.panel draws it at 300 dpi (greyscale)."""
    if letter not in _glyphs:
        apply()
        fig = plt.figure(figsize=(1.2, 0.6), dpi=300)
        fig.text(0.05, 0.2, f"({letter})", fontsize=13, fontweight="bold")
        fig.canvas.draw()
        a = np.asarray(fig.canvas.buffer_rgba())[..., :3].mean(axis=2).astype(np.uint8)
        plt.close(fig)
        ys, xs = np.where(a < 128)
        _glyphs[letter] = a[ys.min() - 2:ys.max() + 3, xs.min() - 2:xs.max() + 3]
    return _glyphs[letter]


def find_letters(img: np.ndarray, letters=string.ascii_lowercase[:12]) -> list[tuple[str, int, int]]:
    """Panel letters in a figure: (letter, x, y) of the top-left corner of each "(x)"."""
    g = img.mean(axis=2).astype(np.float32)
    hits = []
    for l in letters:
        r = match_template(g, glyph(l).astype(np.float32))
        for y, x in zip(*np.where(r >= THRESHOLD)):
            hits.append((float(r[y, x]), l, int(x), int(y)))
    hits.sort(reverse=True)
    # A real letter on a white background also matches pixel by pixel; flat or
    # colour-mapped regions can score high on correlation alone but not on this.
    def looks_like(l, x, y):
        t = glyph(l).astype(np.float32)
        h, w = t.shape
        return float(np.abs(g[y:y + h, x:x + w] - t).mean()) < MAX_PIXEL_DIFF
    kept = []
    for score, l, x, y in hits:   # one letter per place: the best match wins
        h, w = glyph(l).shape
        if looks_like(l, x, y) and all(abs(x - kx) > w or abs(y - ky) > h for _, _, kx, ky in kept):
            kept.append((score, l, x, y))
    return [(l, x, y) for _, l, x, y in kept]


def stamp(img: np.ndarray, letter: str, x: int, y: int, old: str | None = None) -> None:
    """Draw "(letter)" with its top-left corner at (x, y), first clearing the old letter."""
    if old is not None:
        h, w = glyph(old).shape
        img[y:y + h, x:x + w] = 255
    g = glyph(letter)
    h, w = g.shape
    region = img[y:y + h, x:x + w]
    region[:] = np.minimum(region, g[..., None])


def reletter(img: np.ndarray, start: int, name: str) -> tuple[np.ndarray, int]:
    """Rename the panel letters of one part from (a), (b) ... to start at letter number ``start``."""
    img = img.copy()
    found = sorted(find_letters(img), key=lambda t: t[0])
    if not found:                               # no letters: add one at the top left
        h, w = glyph("a").shape
        pad = np.full((h + 30, img.shape[1], 3), 255, np.uint8)
        img = np.vstack([pad, img])
        stamp(img, string.ascii_lowercase[start], 10, 10)
        print(f"  {name}: no letters found, added ({string.ascii_lowercase[start]})")
        return img, start + 1
    got = [l for l, _, _ in found]
    first = string.ascii_lowercase.index(got[0])   # a part of a split figure may start at (b)
    expected = list(string.ascii_lowercase[first:first + len(found)])
    if got != expected:
        raise SystemExit(f"{name}: found panel letters {got}, expected {expected}. "
                         "Check the source image before merging.")
    for l, x, y in found:
        new = string.ascii_lowercase[start + expected.index(l)]
        if new != l:
            stamp(img, new, x, y, old=l)
    print(f"  {name}: ({got[0]})-({got[-1]}) -> ({string.ascii_lowercase[start]})-"
          f"({string.ascii_lowercase[start + len(got) - 1]})")
    return img, start + len(got)


def read(path: Path) -> np.ndarray:
    if not path.is_file():
        raise SystemExit(f"missing figure: {path}")
    return np.asarray(Image.open(path).convert("RGB")).copy()


def hstack(parts: list[np.ndarray]) -> np.ndarray:
    h = max(p.shape[0] for p in parts)
    padded = [np.vstack([p, np.full((h - p.shape[0], p.shape[1], 3), 255, np.uint8)]) for p in parts]
    gap = np.full((h, GAP, 3), 255, np.uint8)
    out = [padded[0]]
    for p in padded[1:]:
        out += [gap, p]
    return np.hstack(out)


def vstack(rows: list[np.ndarray]) -> np.ndarray:
    """Rows left-aligned on a white canvas as wide as the widest row; nothing is resized."""
    w = max(r.shape[1] for r in rows)
    out = []
    for i, r in enumerate(rows):
        if i:
            out.append(np.full((GAP, w, 3), 255, np.uint8))
        out.append(np.hstack([r, np.full((r.shape[0], w - r.shape[1], 3), 255, np.uint8)]))
    return np.vstack(out)


def merge(src: Path, layout: list[list[str]]) -> np.ndarray:
    """``layout``: rows of source file names; letters run left to right, top to bottom."""
    n = 0
    rows = []
    for row in layout:
        parts = []
        for name in row:
            img, n = reletter(read(src / name), n, name)
            parts.append(img)
        rows.append(hstack(parts) if len(parts) > 1 else parts[0])
    return vstack(rows)


MAIN = {
    "Fig1.png": [["fig01.png"]],
    "Fig2.png": [["fig02.png"], ["fig08.png"]],
    "Fig3.png": [["fig03.png"], ["fig10.png"]],
    "Fig4.png": [["fig09.png"]],
    "Fig5.png": [["fig11.png"], ["fig12.png"], ["fig13.png"]],
    "Fig6.png": [["fig15.png"], ["fig16a.png"], ["fig16b.png", "fig16c.png"]],
    "Fig7.png": [["fig06.png"], ["fig14.png"]],
}
SUPP = {"FigS1.png": "fig04.png", "FigS2.png": "fig05.png", "FigS3.png": "fig07.png",
        "FigS4.png": "fig17.png", "FigS5.png": "figS_smd.png", "FigS6.png": "figS_distributions.png",
        "FigS7.png": "figS3.png", "FigS8.png": "figS4.png"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(ROOT / "output" / "paper_figures" / "overleaf"))
    ap.add_argument("--out", default=str(ROOT / "output" / "paper_figures" / "nc"))
    a = ap.parse_args(argv)
    src, out = Path(a.src), Path(a.out)
    (out / "main").mkdir(parents=True, exist_ok=True)
    (out / "supplementary").mkdir(parents=True, exist_ok=True)
    for new, layout in MAIN.items():
        print(new)
        if layout == [layout[0][:1]]:            # a single figure keeps its own letters
            shutil.copyfile(src / layout[0][0], out / "main" / new)
            print(f"  {layout[0][0]}: unchanged")
            continue
        img = merge(src, layout)
        Image.fromarray(img).save(out / "main" / new, dpi=(300, 300))
    for new, old in SUPP.items():
        shutil.copyfile(src / old, out / "supplementary" / new)
        print(f"{new} <- {old}")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
