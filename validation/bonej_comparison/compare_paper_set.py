"""
Compare BRIDGE with BoneJ on the paper set (see export_paper_set.py).

Fill bonej.csv (a copy of bonej_template.csv) with the BoneJ values, in the
units of expected.csv (BV/TV as a fraction; Tb.Th and Tb.Sp in µm, so
multiply BoneJ's mm by 1000; Conn.D in mm^-3; DA as 1 - λmin/λmax; SMI).
Blank cells are skipped. Then:

    python validation/bonej_comparison/compare_paper_set.py --set validation/bonej_comparison/paper_set

Prints, for each measure, the mean difference (bias), its standard deviation,
the 95% limits of agreement and the mean relative difference, writes
agreement.csv and draws Bland-Altman plots (fig_bonej_bland_altman.png).
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

KEYS = ("BVTV", "TbTh_um", "TbSp_um", "ConnD_per_mm3", "DA", "SMI")
LABEL = {"BVTV": "BV/TV", "TbTh_um": "Tb.Th (µm)", "TbSp_um": "Tb.Sp (µm)", "ConnD_per_mm3": "Conn.D (mm⁻³)",
         "DA": "DA", "SMI": "SMI"}


def read(path):
    with open(path) as fh:
        return {r["name"]: r for r in csv.DictReader(fh)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True)
    ap.add_argument("--bonej", help="defaults to <set>/bonej.csv")
    a = ap.parse_args(argv)
    d = Path(a.set)
    ours, bj = read(d / "expected.csv"), read(Path(a.bonej) if a.bonej else d / "bonej.csv")
    rows, pairs = [], {}
    for k in KEYS:
        x, y, kinds = [], [], []
        for n, r in ours.items():
            v = bj.get(n, {}).get(k, "")
            if v.strip():
                x.append(float(r[k]))
                y.append(float(v))
                kinds.append(r["kind"])
        if not x:
            continue
        x, y = np.array(x), np.array(y)
        diff = x - y
        rel = diff / np.where(y != 0, np.abs(y), np.nan) * 100
        rows.append({"measure": k, "n": len(x), "bias": diff.mean(), "sd": diff.std(ddof=1) if len(x) > 1 else 0.0,
                     "loa_low": diff.mean() - 1.96 * (diff.std(ddof=1) if len(x) > 1 else 0.0),
                     "loa_high": diff.mean() + 1.96 * (diff.std(ddof=1) if len(x) > 1 else 0.0),
                     "mean_rel_pct": float(np.nanmean(rel)),
                     "r": float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else None})
        pairs[k] = (x, y, kinds)
        print({kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in rows[-1].items()})
    with open(d / "agreement.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from paper_figures import fig8          # shared paper style: panel letters, larger text
    fig8(pairs, rows, d / "fig_bonej_bland_altman.png", keys=KEYS)
    print(f"written to {d}")


if __name__ == "__main__":
    main()
