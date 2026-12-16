"""
Classifier two-sample test with separate cubes (Supplementary Note 3).

In the original real-against-real floor, each real cube was paired with its
most similar cube from another specimen, so the same cubes appeared in both
sets with opposite labels. That pushes the accuracy below 0.5. Here the cubes
of every specimen are split at random into two halves, A and B, and no cube is
used twice:

  * real against real:       real cubes of A against real cubes of B;
  * generator against real:  real cubes of A against the synthetic matches of B.

The same halves give the mean |SMD| (mean absolute standardised difference, in
SDs of all the real cubes), because the floor of the benchmark uses the same
pairing. Every comparison therefore uses the same number of cubes. As before, whole
specimens are held out in cross-validation. The split is repeated many times.

Uses the saved results only (no new generation or micro-FE):

    python scripts/c2st_disjoint.py --out output/generator_comparison_v4

Writes c2st_disjoint.json next to the results.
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
    """Saved measures of the real cubes and of their synthetic matches."""
    meta = json.loads((out / "real_cubes.json").read_text())
    by = {}
    for p in sorted(out.glob("results_*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                r = gc.add_derived(json.loads(line))
                by.setdefault(r["source"], {})[r["cube"]] = r
    real_d = by.pop("real")
    idx = sorted(real_d)
    real = [real_d[i] for i in idx]
    for r, i in zip(real, idx):
        r["specimen"] = meta["cubes"][i]["specimen"]
    synth = {m: [by[m][i] for i in idx] for m in gc.METHODS
             if m in by and all(i in by[m] for i in idx)}
    synth["real_other"] = [real[j] for j in gc.nearest_other_specimen(real)]
    return real, synth, np.array([r["specimen"] for r in real])


def accuracy(X, y, groups):
    """Accuracy of a logistic regression with whole specimens held out."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    correct = 0
    for tr, te in GroupKFold(n_splits=len(np.unique(groups))).split(X, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        clf.fit(X[tr], y[tr])
        correct += int((clf.predict(X[te]) == y[te]).sum())
    return correct / len(y)


def halves(specimens, rng):
    """Split the cubes of every specimen at random into two halves."""
    a, b, odd = [], [], 0
    for s in np.unique(specimens):
        i = rng.permutation(np.flatnonzero(specimens == s))
        h = len(i) // 2
        if len(i) % 2:            # the spare cube goes to A and B in turn
            h += odd
            odd = 1 - odd
        a += list(i[:h])
        b += list(i[h:])
    return np.array(a), np.array(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="output/generator_comparison_v4")
    ap.add_argument("--repeats", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)

    real, synth, specimens = load(out)
    keys = [k for k in gc.JUDGED if k in real[0]]
    table = lambda rows: np.array([[r[k] for k in keys] for r in rows], float)
    R = table(real)
    S = {m: table(rows) for m, rows in synth.items() if m != "real_other"}
    S["real_disjoint"] = R

    acc = {m: [] for m in S}
    smd = {m: [] for m in S}
    sd = R.std(axis=0, ddof=1)
    rng = np.random.default_rng(args.seed)
    for _ in range(args.repeats):
        a, b = halves(specimens, rng)
        assert not set(a) & set(b)
        y = np.r_[np.zeros(len(a)), np.ones(len(b))]
        g = np.r_[specimens[a], specimens[b]]
        for m in S:
            acc[m].append(accuracy(np.vstack([R[a], S[m][b]]), y, g))
            smd[m].append(float(np.mean(np.abs(S[m][b].mean(0) - R[a].mean(0)) / sd)))

    def spread(v):
        return {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)),
                "p2.5": float(np.percentile(v, 2.5)), "p97.5": float(np.percentile(v, 97.5))}

    partners = gc.nearest_other_specimen(real)
    floor = table(synth["real_other"])
    res = {"n_cubes": len(real), "n_specimens": int(len(np.unique(specimens))),
           "measures": keys, "repeats": args.repeats, "seed": args.seed,
           "distinct_partner_cubes": len(set(partners)),
           "reused_cubes_floor": gc.classifier_accuracy(R, floor, specimens),
           "reused_cubes_floor_smd": float(np.mean(np.abs(floor.mean(0) - R.mean(0)) / sd)),
           "accuracy": {m: spread(v) for m, v in acc.items()},
           "mean_abs_smd": {m: spread(v) for m, v in smd.items()}}
    (out / "c2st_disjoint.json").write_text(json.dumps(res, indent=1))

    print(f"{len(real)} cubes, {res['n_specimens']} specimens, {args.repeats} random splits")
    print(f"original floor: accuracy {res['reused_cubes_floor']:.2f}, mean |SMD| "
          f"{res['reused_cubes_floor_smd']:.2f} ({len(set(partners))} different cubes used as partners)\n")
    print(f"{'compared with real cubes':44s} accuracy      mean |SMD|")
    for m, v in sorted(res["mean_abs_smd"].items(), key=lambda kv: kv[1]["mean"]):
        name = "Real, separate cubes" if m == "real_disjoint" else gc.LABELS.get(m, m)
        c = res["accuracy"][m]
        print(f"{name:44s} {c['mean']:.2f} +- {c['sd']:.2f}  {v['mean']:.2f} +- {v['sd']:.2f}")


if __name__ == "__main__":
    main()
