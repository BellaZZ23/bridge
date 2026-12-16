"""
Common style for the figures of the BRIDGE paper.

Every paper figure calls ``apply()`` before plotting and ``panel(ax, "a")``
to put a bold panel letter at the top left of each panel, so that letters,
fonts and sizes are the same in every figure (supervisor feedback: panel
letters (a), (b), ... on the figures and text readable at print size).
Titles that only repeat the caption are left out; the caption carries them.
"""
from __future__ import annotations

import matplotlib as mpl

BLUE, ORANGE, GREEN, GREY = "#1D5C8C", "#E0662E", "#16A34A", "#64748B"


def apply():
    mpl.rcParams.update({
        "font.size": 11, "axes.titlesize": 11.5, "axes.labelsize": 11,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
        "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 300, "savefig.bbox": "tight", "font.family": "DejaVu Sans",
    })


def panel(ax, letter, x=-0.16, y=1.04, **kw):
    """Bold panel letter, e.g. (a), at the top left of ``ax``."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=13, fontweight="bold",
            va="bottom", ha="left", **kw)
