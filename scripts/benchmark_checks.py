"""
Follow-up checks on the generator benchmark (Section 4.3), from the saved
results only (no new generation or micro-FE):

  * mean |SMD| per specimen for the perforated preset;
  * classifier accuracy on each judged measure alone, and on all judged
    measures with BS/BV, Tb.Sp and Tb.N left out;
  * the overall scores with Tb.N from the plate model (BV/TV / Tb.Th).

    python scripts/benchmark_checks.py --out output/generator_comparison_v4

Writes benchmark_checks.json next to the results.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from trabecular import generator_comparison as gc   # noqa: E402


def load(out: Path):
    meta = json.loads((out / "real_cubes.json").read_text())
    rows = [gc.add_derived(json.loads(l)) for p in sorted(out.glob("results_*.jsonl"))
            for l in open(p) if l.strip()]
    by = {}
    for r in rows:
        by.setdefault(r["source"], {})[r["cube"]] = r
    real_d = by.pop("real")
    idx = sorted(real_d)
    real = [real_d[i] for i in idx]
    for r, i in zip(real, idx):
        r["specimen"] = meta["cubes"][i]["specimen"]
    methods = [m for m in gc.METHODS if m in by and all(i in by[m] for i in idx)]
    synth = {m: [by[m][i] for i in idx] for m in methods}
    synth["real_other"] = [real[j] for j in gc.nearest_other_specimen(real)]
    return real, synth, np.array([r["specimen"] for r in real])


def score(real, rows, keys):
    out = []
    for k in keys:
        rv = np.array([r[k] for r in real], float)
        sv = np.array([r[k] for r in rows], float)
        out.append(abs(sv.mean() - rv.mean()) / rv.std(ddof=1))
    return float(np.mean(out))


def acc(real, rows, keys, groups):
    Xr = np.column_stack([[r[k] for r in real] for k in keys])
    Xs = np.column_stack([[r[k] for r in rows] for k in keys])
    return gc.classifier_accuracy(Xr, Xs, groups)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", default="ours_perf15")
    a = ap.parse_args(argv)
    out = Path(a.out)
    real, synth, groups = load(out)
    J = list(gc.JUDGED)
    m = a.method
    res = {"judged": J, "method": m}

    per = {}
    for s in sorted(set(groups)):
        sel = groups == s
        r_s = [r for r, k in zip(real, sel) if k]
        y_s = [r for r, k in zip(synth[m], sel) if k]
        # SDs of all real cubes, as in the overall score
        vals = []
        for k in J:
            rv_all = np.array([r[k] for r in real], float)
            vals.append(abs(np.mean([r[k] for r in y_s]) - np.mean([r[k] for r in r_s])) / rv_all.std(ddof=1))
        per[str(s)] = {"n": int(sel.sum()), "mean_abs_smd": float(np.mean(vals))}
    res["per_specimen"] = per

    res["single_measure_accuracy"] = {k: acc(real, synth[m], [k], groups) for k in J}
    left = [k for k in J if k not in ("BSBV_per_mm", "TbSp_um", "TbN_per_mm")]
    res["accuracy_without_BSBV_TbSp_TbN"] = acc(real, synth[m], left, groups)
    res["accuracy_all"] = acc(real, synth[m], J, groups)

    def plate(rows):
        return [dict(r, TbN_per_mm=r["BVTV"] / (r["TbTh_um"] / 1000.0)) for r in rows]
    base = {k: score(real, v, J) for k, v in synth.items()}
    pl = {k: score(plate(real), plate(v), J) for k, v in synth.items()}
    res["scores"] = base
    res["scores_plate_TbN"] = pl
    res["rank"] = sorted(base, key=base.get)
    res["rank_plate_TbN"] = sorted(pl, key=pl.get)
    res["max_score_shift_plate_TbN"] = float(max(abs(pl[k] - base[k]) for k in base))
    res["plate_TbN_abs_smd"] = {k: abs(np.mean([r["BVTV"] / r["TbTh_um"] * 1000 for r in v]) -
                                       np.mean([r["BVTV"] / r["TbTh_um"] * 1000 for r in real])) /
                                np.std([r["BVTV"] / r["TbTh_um"] * 1000 for r in real], ddof=1)
                                for k, v in synth.items()}
    (out / "benchmark_checks.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
