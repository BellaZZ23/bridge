"""
Summary of the loaded case study over several porcine specimens: DVC
agreement with BoneDVC (BRIDGE and spam) and micro-FE against DVC, one row
per specimen, with means and ranges.

    python scripts/porcine_summary.py --runs 544_T8T10_intact=output/porcine_case,output/porcine_case_bin3 \
        551_T8T10_intact=output/porcine_551_T8T10_intact ... --out output/porcine_summary

Each run is NAME=DVC_FOLDER[,FE_FOLDER] (the FE folder defaults to the DVC one).
Writes summary.csv, summary.json and fig_porcine_summary.png.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in a.runs:
        name, paths = spec.split("=", 1)
        dvc_dir, *fe = paths.split(",")
        fe_dir = fe[0] if fe else dvc_dir
        r = json.loads((Path(dvc_dir) / "results.json").read_text())
        f = json.loads((Path(fe_dir) / "fe_results.json").read_text())
        c = r["comparison"]
        rows.append({
            "specimen": name,
            "bonedvc_nodes": c["BRIDGE_vs_BoneDVC"]["n"],
            "disp_z_um": r["mean_disp_um"]["BRIDGE"][0], "disp_y_um": r["mean_disp_um"]["BRIDGE"][1],
            "disp_x_um": r["mean_disp_um"]["BRIDGE"][2],
            "mean_ezz_region_pct": r["mean_strain"]["ezz"]["BRIDGE"] * 100,
            "bridge_rmse_um": c["BRIDGE_vs_BoneDVC"]["rmse_um"], "spam_rmse_um": c["spam_vs_BoneDVC"]["rmse_um"],
            "bridge_spam_rmse_um": c["BRIDGE_vs_spam"]["rmse_um"],
            "bridge_r_min": min(c["BRIDGE_vs_BoneDVC"][f"r_u{n}"] for n in "zyx"),
            "spam_converged": r["spam_converged"],
            "seconds_bridge": r["seconds_bridge"], "seconds_spam": r["seconds_spam"],
            "fe_elements": f["elements"],
            "fe_r_uz": f["uz"]["r"], "fe_r_uy": f["uy"]["r"], "fe_r_ux": f["ux"]["r"],
            "fe_rmse_uz_um": f["uz"]["rmse_um"], "fe_rmse_uy_um": f["uy"]["rmse_um"], "fe_rmse_ux_um": f["ux"]["rmse_um"],
            "range_uz_um": f["uz"]["range_dvc_um"],
            "ezz_dvc_pct": f["ezz"]["dvc_mean"] * 100, "ezz_fe_pct": f["ezz"]["fe_mean"] * 100,
            "ezz_r": f["ezz"]["r"], "ezz_sd_dvc_pct": f["ezz"]["dvc_sd"] * 100, "ezz_sd_fe_pct": f["ezz"]["fe_sd"] * 100,
        })
    keys = list(rows[0])
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    agg = {k: {"mean": float(np.mean([r[k] for r in rows])), "min": float(np.min([r[k] for r in rows])),
               "max": float(np.max([r[k] for r in rows]))} for k in keys if k != "specimen"}
    (out / "summary.json").write_text(json.dumps({"rows": rows, "aggregate": agg}, indent=1))
    for r in rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paper_figures import fig16c       # vertebrae numbered 1..n in the order given to --runs
    fig16c(rows, out / "fig_porcine_summary.png", letter=None)


if __name__ == "__main__":
    main()
