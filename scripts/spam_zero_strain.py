"""
spam's local DVC on the repeated, unloaded bone scans of the zero-strain test,
side by side with BRIDGE (scripts/dvc_zero_strain.py).

The same central region (256 x 224 x 224 voxels) of each pair is contrast-
equalised exactly as for BRIDGE. spam follows its usual workflow: a global
registration (spam.DIC.register) gives the rigid offset between the scans,
which seeds every node; spam.DIC.ldic then correlates independent cubic
windows of 2*hws+1 voxels on a grid with the same spacing as the BRIDGE blocks
(hws = block / 2), every window lying wholly inside the image, with its default affine shape function and linear
interpolation. Strains are computed from the node displacements by the same
central differences as BRIDGE, so both codes are scored identically:
systematic error = mean |mean strain component|, random error = mean SD of
the components (microstrain), on the interior nodes. Only converged nodes
(returnStatus 2) are used; the fraction is reported.

    python scripts/spam_zero_strain.py --pairs "data/real/VOI*/specimen*/*Scan1.dcm" \
        --voxel-um 39 --blocks 16 24 32 48 --out output/dvc_zero_strain_spam --resume

spam needs gmsh for its mesh module only; if gmsh cannot load, put a dummy
gmsh.py on PYTHONPATH. Writes results.json and results.csv.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from trabecular import dvc_workflow as W  # noqa: E402
from trabecular.benchmark import COMPONENTS_E, strain_from_grid  # noqa: E402
from dvc_zero_strain import central, load  # noqa: E402


def spam_zero_strain(a, b, block, processes=1):
    import spam.DIC as D
    t0 = time.perf_counter()
    reg = D.register(a, b, PhiRigid=True, maxIterations=100, verbose=False)
    centre = (np.array(a.shape) - 1) / 2.0
    # independent windows that lie wholly inside the image, as the BRIDGE blocks
    # do: centres k*block + block/2, window [centre - hws, centre + hws]
    hws = block // 2
    axes = [np.arange(hws, n - hws, block) for n in a.shape]
    axes = [ax[ax + hws <= n - 1] for ax, n in zip(axes, a.shape)]
    g = np.meshgrid(*axes, indexing="ij")
    nodes = np.stack([x.ravel() for x in g], axis=1).astype(float)
    dims = tuple(len(ax) for ax in axes)
    guess = D.applyRegistrationToPoints(reg["Phi"], centre, nodes, applyF="no", nProcesses=1)
    t_reg = time.perf_counter() - t0
    t1 = time.perf_counter()
    phi, rs, *_ = D.ldic(a, b, nodes, np.array([hws] * 3), processes=processes, PhiField=guess)
    t_ldic = time.perf_counter() - t1
    ok = (rs == 2).reshape(dims)
    u = phi[:, :3, 3].T.reshape((3,) + dims).astype(float)
    u[:, ~ok] = np.nan
    e = strain_from_grid(u, float(block))
    out = {"block": block, "nodes": int(ok.sum()), "nodes_total": int(ok.size),
           "converged_fraction": float(ok.mean()), "seconds_register": round(t_reg, 1),
           "seconds": round(t_ldic, 1), "processes": processes}
    for d, n in enumerate("zyx"):
        out[f"rigid_u{n}_vox"] = float(np.nanmean(u[d]))
    means, sds = [], []
    for c in COMPONENTS_E:
        ec = e.get(c)
        if ec is None:
            continue
        inner = ec[1:-1, 1:-1, 1:-1] if min(ec.shape) > 2 else ec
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--voxel-um", type=float, required=True)
    ap.add_argument("--blocks", nargs="+", type=int, default=[16, 24, 32, 48])
    ap.add_argument("--processes", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "output" / "dvc_zero_strain_spam"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    if a.resume and (out / "results.json").exists():
        rows = json.loads((out / "results.json").read_text())["rows"]
    done = {(r["pair"], r["block"]) for r in rows}
    for f1 in sorted({p for g in a.pairs for p in glob.glob(g)}):
        f2 = f1.replace("Scan1", "Scan2")
        if f2 == f1 or not Path(f2).exists():
            print(f"skip {f1}: no matching Scan2", flush=True)
            continue
        name = Path(f1).stem.replace("_Scan1", "")
        if all((name, b) in done for b in a.blocks):
            continue
        ref, defd = central(load(f1)), central(load(f2))
        if ref.shape != defd.shape:
            print(f"skip {name}: shapes differ", flush=True)
            continue
        ra = W.equalise_contrast(ref.astype(np.float32))
        rb = W.equalise_contrast(defd.astype(np.float32))
        for b in a.blocks:
            if (name, b) in done:
                continue
            r = spam_zero_strain(ra, rb, b, a.processes)
            r.update(pair=name, shape_zyx=list(ref.shape))
            rows.append(r)
            print(f"{name:16s} block {b:2d}: systematic {r['systematic_ue']:.0f} ue, random {r['random_ue']:.0f} ue, "
                  f"converged {r['converged_fraction']:.2f}, {r['seconds']} s", flush=True)
            (out / "results.json").write_text(json.dumps({"voxel_um": a.voxel_um, "cpu_count": os.cpu_count(),
                                                          "rows": rows}, indent=1))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"written to {out}")


if __name__ == "__main__":
    main()
