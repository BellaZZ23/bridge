"""
Loaded case study, part 1: DVC between the unloaded (50 N) and loaded
(6,500 N) scans of a porcine vertebra (Palanca, Oliviero and Dall'Ara, 2022;
ORDA doi:10.15131/shef.data.16732441), with BRIDGE and with spam, compared
with the published BoneDVC displacements of the same test.

Inputs are the trabecular region cut by scripts/prepare_porcine.py --crop
(the loaded crop shifted by the rigid motion of the bone, recorded in
voi.json). Both codes correlate the same contrast-equalised crops on the same
grid; the crop offset is added back so that displacements are those of the
experiment. The BoneDVC nodes (micrometres, voxel i at (i + 0.5) x 39 um)
inside the region are compared with the BRIDGE and spam fields interpolated
to them.

    python scripts/porcine_case_dvc.py --folder data/porcine_vertebra \
        --bonedvc DVC_results/intact/Sp1.txt --block 48 --step 24 --out output/porcine_case

Writes dvc_fields.npz, results.json and fig_porcine_dvc.png.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from trabecular import dvc_workflow as W  # noqa: E402
from trabecular.benchmark import run_dvc, strain_from_grid  # noqa: E402


def interp(u, axes, pts):
    """Trilinear interpolation of a (3, nz, ny, nx) grid at points (N, 3) in voxels."""
    from scipy.interpolate import RegularGridInterpolator
    out = np.empty((len(pts), 3))
    for d in range(3):
        f = RegularGridInterpolator(axes, u[d], bounds_error=False, fill_value=np.nan)
        out[:, d] = f(pts)
    return out


def spam_field(a, b, block, step, processes=1):
    import spam.DIC as D
    hws = block // 2
    axes = [np.arange(hws, n - hws, step) for n in a.shape]
    axes = [ax[ax + hws <= n - 1] for ax, n in zip(axes, a.shape)]
    g = np.meshgrid(*axes, indexing="ij")
    nodes = np.stack([x.ravel() for x in g], axis=1).astype(float)
    reg = D.register(a, b, PhiRigid=True, maxIterations=100, verbose=False)
    guess = D.applyRegistrationToPoints(reg["Phi"], (np.array(a.shape) - 1) / 2.0, nodes, applyF="no", nProcesses=1)
    phi, rs, *_ = D.ldic(a, b, nodes, np.array([hws] * 3), processes=processes, PhiField=guess)
    dims = tuple(len(x) for x in axes)
    u = phi[:, :3, 3].T.reshape((3,) + dims).astype(float)
    ok = (rs == 2).reshape(dims)
    u[:, ~ok] = np.nan
    return u, [x.astype(float) for x in axes], float(ok.mean())


def stats(meas, ref):
    ok = np.all(np.isfinite(meas), axis=1) & np.all(np.isfinite(ref), axis=1)
    d = meas[ok] - ref[ok]
    out = {"n": int(ok.sum()), "rmse_um": float(np.sqrt(np.mean(np.sum(d ** 2, axis=1))))}
    for k, n in enumerate("zyx"):
        out[f"bias_u{n}_um"] = float(d[:, k].mean())
        out[f"sd_u{n}_um"] = float(d[:, k].std())
        out[f"r_u{n}"] = float(np.corrcoef(meas[ok, k], ref[ok, k])[0, 1]) if ok.sum() > 2 else None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--bonedvc", required=True, help="BoneDVC node table (Node x y z u v w, um)")
    ap.add_argument("--voxel-um", type=float, default=39.0)
    ap.add_argument("--block", type=int, default=48)
    ap.add_argument("--step", type=int, default=24)
    ap.add_argument("--out", default=str(ROOT / "output" / "porcine_case"))
    a = ap.parse_args(argv)
    folder, out = Path(a.folder), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((folder / "voi.json").read_text())
    z0, z1, y0, y1, x0, x1 = meta["crop_zyx"]
    off = np.array(meta["offset_loaded_zyx"], float)
    ref = np.load(glob.glob(str(folder / "*unloaded*_voi.npy"))[0]).astype(np.float32)
    mov = np.load([f for f in glob.glob(str(folder / "*loaded*_voi.npy")) if "unloaded" not in f][0]).astype(np.float32)
    ra, rb = W.equalise_contrast(ref), W.equalise_contrast(mov)
    vox = a.voxel_um

    t = time.perf_counter()
    res = run_dvc(ra, rb, block=a.block, step=a.step)
    t_b = time.perf_counter() - t
    ub = res.u + off[:, None, None, None]                 # experiment displacement (voxels)
    axb = [np.asarray(x, float) for x in res.axes]
    t = time.perf_counter()
    us, axs, conv = spam_field(ra, rb, a.block, a.step)
    t_s = time.perf_counter() - t
    us = us + off[:, None, None, None]

    # BoneDVC nodes inside the region (voxel coordinates of the crop)
    d = np.loadtxt(a.bonedvc, skiprows=1)
    xyz_um, uvw_um = d[:, 1:4], d[:, 4:7]
    p_full = xyz_um[:, ::-1] / vox - 0.5                   # (z, y, x) in full-scan voxels
    p = p_full - np.array([z0, y0, x0], float)
    inside = np.all((p >= a.block / 2) & (p <= np.array(ref.shape) - 1 - a.block / 2), axis=1)
    p, u_bone = p[inside], uvw_um[inside][:, ::-1]          # (uz, uy, ux) um
    mb = interp(ub, axb, p) * vox
    ms = interp(us, axs, p) * vox
    rows = {"BRIDGE_vs_BoneDVC": stats(mb, u_bone), "spam_vs_BoneDVC": stats(ms, u_bone),
            "BRIDGE_vs_spam": stats(mb, ms)}
    eb, es = strain_from_grid(ub, float(a.step)), strain_from_grid(us, float(a.step))
    inner = (slice(1, -1),) * 3
    summary = {"crop_zyx": meta["crop_zyx"], "offset_loaded_zyx": meta["offset_loaded_zyx"], "block": a.block,
               "step": a.step, "voxel_um": vox, "bonedvc_nodes_in_region": int(inside.sum()),
               "seconds_bridge": round(t_b, 1), "seconds_spam": round(t_s, 1), "spam_converged": conv,
               "mean_disp_um": {"BRIDGE": (np.nanmean(ub, axis=(1, 2, 3)) * vox).tolist(),
                                "spam": (np.nanmean(us, axis=(1, 2, 3)) * vox).tolist(),
                                "BoneDVC": u_bone.mean(0).tolist()},
               "mean_strain": {c: {"BRIDGE": float(np.nanmean(eb[c][inner])), "spam": float(np.nanmean(es[c][inner]))}
                               for c in ("ezz", "eyy", "exx")},
               "sd_ezz": {"BRIDGE": float(np.nanstd(eb["ezz"][inner])), "spam": float(np.nanstd(es["ezz"][inner]))},
               "comparison": rows}
    print(json.dumps(summary, indent=1))
    (out / "results.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(out / "dvc_fields.npz", u_bridge=ub, axes_bridge_z=axb[0], axes_bridge_y=axb[1],
                        axes_bridge_x=axb[2], u_spam=us, axes_spam_z=axs[0], axes_spam_y=axs[1],
                        axes_spam_x=axs[2], bonedvc_pts=p, bonedvc_u_um=u_bone)

    from paper_figures import fig16a       # BRIDGE and spam against BoneDVC, displacement only
    fig16a(out, out / "fig_porcine_dvc.png", letter=None)


if __name__ == "__main__":
    main()
