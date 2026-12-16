"""
Zero-strain errors of BRIDGE and spam on the same nine pairs of repeated bone
scans: mean +/- SD over pairs against sub-volume size, with single pairs.

    python scripts/plot_zero_strain_comparison.py --bridge output/dvc_zero_strain \
        --spam output/dvc_zero_strain_spam --out output/dvc_zero_strain_spam

Writes fig_zero_strain_bridge_spam.png and summary.csv.
"""
from __future__ import annotations

import argparse
import sys
import csv
import json
from pathlib import Path

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bridge", required=True)
    ap.add_argument("--spam", required=True)
    ap.add_argument("--voxel-um", type=float, default=39.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    B = json.loads((Path(a.bridge) / "results.json").read_text())["rows"]
    S = json.loads((Path(a.spam) / "results.json").read_text())["rows"]
    pairs = sorted({r["pair"] for r in B} & {r["pair"] for r in S})
    blocks = sorted({r["block"] for r in B} & {r["block"] for r in S})
    get = lambda rows, p, b: next(r for r in rows if r["pair"] == p and r["block"] == b)
    summ = []
    for b in blocks:
        rb = [get(B, p, b) for p in pairs]
        rs = [get(S, p, b) for p in pairs]
        summ.append({"block": b, "size_mm": b * a.voxel_um / 1000, "pairs": len(pairs),
                     "bridge_systematic_mean": np.mean([r["systematic_ue"] for r in rb]),
                     "bridge_systematic_sd": np.std([r["systematic_ue"] for r in rb]),
                     "bridge_random_mean": np.mean([r["random_ue"] for r in rb]),
                     "bridge_random_sd": np.std([r["random_ue"] for r in rb]),
                     "bridge_seconds": np.mean([r["seconds"] for r in rb]),
                     "spam_systematic_mean": np.mean([r["systematic_ue"] for r in rs]),
                     "spam_systematic_sd": np.std([r["systematic_ue"] for r in rs]),
                     "spam_random_mean": np.mean([r["random_ue"] for r in rs]),
                     "spam_random_sd": np.std([r["random_ue"] for r in rs]),
                     "spam_seconds": np.mean([r["seconds"] + r["seconds_register"] for r in rs]),
                     "spam_converged_min": min(r["converged_fraction"] for r in rs),
                     "spam_over_bridge_random": np.mean([s["random_ue"] / q["random_ue"] for s, q in zip(rs, rb)])})
    out = Path(a.out)
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paper_style import apply, panel
    apply()
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
    x = np.array([s["size_mm"] for s in summ])
    for k, (key, lab) in enumerate((("systematic", "Systematic error (µε)"), ("random", "Random error (µε)"))):
        for code, rows, col, dx in (("BRIDGE", B, "#1D5C8C", 0.985), ("spam", S, "#E0662E", 1.015)):
            for p in pairs:
                ax[k].plot(x * dx, [get(rows, p, b)[f"{key}_ue"] for b in blocks], "-", color=col, lw=0.6, alpha=0.35)
            ax[k].errorbar(x * dx, [s[f"{code.lower()}_{key}_mean"] for s in summ],
                           yerr=[s[f"{code.lower()}_{key}_sd"] for s in summ], fmt="o-", color=col, lw=2,
                           capsize=3, label=f"{code} (mean ± SD of {len(pairs)} pairs)")
        ax[k].set_xlabel("sub-volume size (mm)")
        ax[k].set_ylabel(lab)
        ax[k].set_yscale("log")
        ax[k].grid(alpha=0.3)
    ax[1].legend()
    panel(ax[0], "a", x=-0.18); panel(ax[1], "b", x=-0.18)
    fig.tight_layout()
    fig.savefig(out / "fig_zero_strain_bridge_spam.png")
    for s in summ:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})


if __name__ == "__main__":
    main()
