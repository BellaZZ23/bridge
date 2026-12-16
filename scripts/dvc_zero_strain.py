"""
DVC precision from repeated scans of an unloaded specimen ("zero-strain" test).

Two scans of the same specimen without load differ only by a rigid motion and
image noise, so any strain the DVC reports is error. Following the usual
practice for bone (see the review by Dall'Ara and Tozzi, 2022), the
systematic error (accuracy) is the mean absolute value of the mean strain
components, and the random error (precision) the mean of their standard
deviations, both in microstrain, for a range of block (sub-volume) sizes.

    python scripts/dvc_zero_strain.py --pairs "data/real/VOI1/specimen01/*Scan1.dcm" \\
        --voxel-um 39 --blocks 16 24 32 48 --out output/dvc_zero_strain

For each Scan1 the matching Scan2 in the same folder is used. Output:
results.json, results.csv and fig_zero_strain.png.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trabecular import dvc_workflow as W  # noqa: E402
from trabecular.benchmark import COMPONENTS_E, read_volume, run_dvc  # noqa: E402

MAX_SHAPE = (256, 224, 224)       # central region used (memory and time)


def load(path):
    p = str(path)
    if p.lower().endswith(".dcm"):
        from trabecular.volume_io import read_dicom
        with open(p, "rb") as fh:
            return read_dicom([fh])
    return read_volume(p)


def central(vol, shape=MAX_SHAPE):
    sl = tuple(slice(max(0, (n - m) // 2), max(0, (n - m) // 2) + min(n, m)) for n, m in zip(vol.shape, shape))
    return vol[sl]


def zero_strain(ref, defd, block, equalise=True):
    a, b = ref.astype(np.float32), defd.astype(np.float32)
    if equalise:
        a, b = W.equalise_contrast(a), W.equalise_contrast(b)
    t0 = time.perf_counter()
    res = run_dvc(a, b, block=block, step=block)            # independent blocks
    secs = time.perf_counter() - t0
    ok = np.all(np.isfinite(res.u), axis=0)
    out = {"block": block, "blocks": int(ok.sum()), "blocks_total": int(ok.size), "seconds": round(secs, 1)}
    for d, n in enumerate("zyx"):
        out[f"rigid_u{n}_vox"] = float(np.nanmean(res.u[d]))
    means, sds = [], []
    for c in COMPONENTS_E:
        e = res.strain.get(c)
        if e is None:
            continue
        inner = e[1:-1, 1:-1, 1:-1] if min(e.shape) > 2 else e
        v = inner[np.isfinite(inner)] * 1e6
        if v.size < 3:
            continue
        out[f"mean_{c}_ue"] = float(v.mean())
        out[f"sd_{c}_ue"] = float(v.std())
        means.append(abs(v.mean()))
        sds.append(v.std())
    out["systematic_ue"] = float(np.mean(means)) if means else None
    out["random_ue"] = float(np.mean(sds)) if sds else None
    return out


def figure(rows, path, voxel_um):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    blocks = sorted({r["block"] for r in rows})
    for key, a, lab in (("systematic_ue", ax[0], "Systematic error (µε)"), ("random_ue", ax[1], "Random error (µε)")):
        for name in sorted({r["pair"] for r in rows}):
            rr = sorted([r for r in rows if r["pair"] == name], key=lambda r: r["block"])
            a.plot([r["block"] * voxel_um / 1000 for r in rr], [r[key] for r in rr], "-", color="#94A3B8", lw=0.8)
        m = [np.mean([r[key] for r in rows if r["block"] == b]) for b in blocks]
        a.plot([b * voxel_um / 1000 for b in blocks], m, "o-", color="#1D5C8C", lw=2, label="mean of pairs")
        a.set_xlabel("sub-volume size (mm)")
        a.set_ylabel(lab)
        a.set_yscale("log")
        a.grid(alpha=0.3)
    ax[0].legend()
    fig.suptitle(f"DVC zero-strain test on repeated scans ({len({r['pair'] for r in rows})} pairs, {voxel_um:g} µm voxels)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", nargs="+", required=True, help="glob(s) matching the first scan of each pair (…Scan1…)")
    ap.add_argument("--voxel-um", type=float, required=True)
    ap.add_argument("--blocks", nargs="+", type=int, default=[16, 24, 32, 48])
    ap.add_argument("--no-equalise", action="store_true")
    ap.add_argument("--resume", action="store_true", help="keep rows already in results.json and skip them")
    ap.add_argument("--out", default=str(ROOT / "output" / "dvc_zero_strain"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    firsts = sorted({p for g in a.pairs for p in glob.glob(g)})
    rows = []
    prev = out / "results.json"
    if a.resume and prev.exists():
        rows = json.loads(prev.read_text())["rows"]
    done = {(r["pair"], r["block"]) for r in rows}
    for f1 in firsts:
        f2 = f1.replace("Scan1", "Scan2")
        if f2 == f1 or not Path(f2).exists():
            print(f"skip {f1}: no matching Scan2")
            continue
        name = Path(f1).stem.replace("_Scan1", "")
        if all((name, b) in done for b in a.blocks):
            continue
        ref, defd = central(load(f1)), central(load(f2))
        if ref.shape != defd.shape:
            print(f"skip {name}: shapes differ")
            continue
        for b in a.blocks:
            if (name, b) in done:
                continue
            r = zero_strain(ref, defd, b, equalise=not a.no_equalise)
            r.update({"pair": name, "shape_zyx": list(ref.shape)})
            rows.append(r)
            print(f"{name:20s} block {b:2d}: systematic {r['systematic_ue']:.0f} ue, random {r['random_ue']:.0f} ue, "
                  f"rigid ({r['rigid_uz_vox']:.2f}, {r['rigid_uy_vox']:.2f}, {r['rigid_ux_vox']:.2f}) vox, {r['seconds']} s",
                  flush=True)
            (out / "results.json").write_text(json.dumps({"voxel_um": a.voxel_um, "rows": rows}, indent=1))
    (out / "results.json").write_text(json.dumps({"voxel_um": a.voxel_um, "rows": rows}, indent=1))
    keys = sorted({k for r in rows for k in r})
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    if rows:
        figure(rows, out / "fig_zero_strain.png", a.voxel_um)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
