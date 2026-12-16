"""
End-to-end case study on a real specimen, with the time of every step.

Uses two repeated micro-CT scans of the same unloaded specimen (Scan1,
Scan2). The pipeline runs as a user would run it, and adds a known
mechanical deformation so that the DVC can be checked against the truth on
real images with real scan-to-scan noise:

  1. load both scans (DICOM)
  2. segment Scan1 (Gaussian smoothing + Otsu, largest component)
  3. morphometrics of the real bone
  4. generate a synthetic volume matched to its BV/TV and Tb.Th
  5. micro-FE in compression on the real bone and on the synthetic bone
  6. deform Scan2 by the FE displacement field of the real bone
  7. DVC between Scan1 and the deformed Scan2; compare with the FE field
  8. quantum bridge: cubes of the real mask -> morphometrics -> PCA ->
     angle encoding -> reduced, encoded ZIP

    python scripts/end_to_end_case.py \\
        --scan1 data/real/VOI1/specimen01/Specimen1_VOI1_Scan1.dcm \\
        --scan2 data/real/VOI1/specimen01/Specimen1_VOI1_Scan2.dcm \\
        --voxel-um 39 --out output/end_to_end

Output: results.json (numbers and timings), case_fields.npz (for redrawing
the figure with scripts/paper_figures.py fig15), fig_case_study.png,
quantum_ready.zip.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "fe_coupling"), str(ROOT / "scripts")]

TIMES = {}


class step:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t = time.perf_counter()
        print(f"[{self.name}] ...", flush=True)

    def __exit__(self, *a):
        TIMES[self.name] = round(time.perf_counter() - self.t, 1)
        print(f"[{self.name}] {TIMES[self.name]} s", flush=True)


def central(vol, shape, origin=None):
    if origin is not None:
        return vol[tuple(slice(o, o + m) for o, m in zip(origin, shape))]
    sl = tuple(slice(max(0, (n - m) // 2), max(0, (n - m) // 2) + min(n, m)) for n, m in zip(vol.shape, shape))
    return vol[sl]


def segment(gray):
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu
    g = ndi.gaussian_filter(gray.astype(np.float32), 1.0)
    m = g > threshold_otsu(g)
    lab, n = ndi.label(m, ndi.generate_binary_structure(3, 2))
    if n > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        m = lab == sizes.argmax()
    return m


def grid_strain_of_field(u, axes, step):
    """Strain of a dense field at the DVC block centres, by the same central
    differences as the DVC (so both are filtered alike)."""
    from trabecular.benchmark import strain_from_grid
    from trabecular.dvc_workflow import reference_displacement
    g = np.meshgrid(*axes, indexing="ij")
    pts = np.stack([a.ravel() for a in g], axis=1)
    U = reference_displacement(u, pts).T.reshape((3,) + g[0].shape)
    return U, strain_from_grid(U, step)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scan1", required=True)
    ap.add_argument("--scan2", required=True)
    ap.add_argument("--voxel-um", type=float, required=True)
    ap.add_argument("--region", nargs=3, type=int, default=[192, 160, 160], help="region size Z Y X")
    ap.add_argument("--origin", nargs=3, type=int, default=None,
                    help="region origin Z Y X (default: centred). Choose trabecular bone without "
                         "cortex or cement; compare_generators.py cubes lists screened regions.")
    ap.add_argument("--strain", type=float, default=0.01, help="applied compression")
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--out", default=str(ROOT / "output" / "end_to_end"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vox = a.voxel_um
    from scipy.ndimage import zoom
    from trabecular.volume_io import read_dicom
    from trabecular import dvc_workflow as W
    from trabecular.benchmark import run_dvc
    from trabecular.generator_comparison import measure
    from trabecular.fe.coupling import run_fe_analysis
    from trabecular.validation import fe_displacement_to_voxel_field
    from trabecular import datasets as D, bridge as B
    t_all = time.perf_counter()
    res = {"scan1": a.scan1, "scan2": a.scan2, "voxel_um": vox, "region_zyx": a.region, "origin_zyx": a.origin}

    with step("1 load"):
        with open(a.scan1, "rb") as f1, open(a.scan2, "rb") as f2:
            s1 = central(read_dicom([f1]), a.region, a.origin).astype(np.float32)
            s2 = central(read_dicom([f2]), a.region, a.origin).astype(np.float32)
    with step("2 segment"):
        mask = segment(s1)
    with step("3 morphometrics"):
        morph = measure(mask, vox, fe=False)
        res["real"] = {k: float(morph[k]) for k in ("BVTV", "TbTh_um", "TbSp_um", "TbN_per_mm", "ConnD_per_mm3", "SMI", "DA")}
    with step("4 generate matched synthetic"):
        p = {"group": "match", "index": 0, "seed": 7, "bvtv_target": res["real"]["BVTV"],
             "tbth_target_um": res["real"]["TbTh_um"], "aniso_ratio": 2.0, "perforation": 0.15}
        syn = D.generate_sample(p, mask.shape, vox, close_iters=1)["mask"].astype(bool)
        m2 = measure(syn, vox, fe=False)
        res["synthetic"] = {k: float(m2[k]) for k in res["real"]}
    # FE on the bone binned by 2 (78 µm) to keep the solve to about a minute
    def binned(m):
        z, y, x = (n // 2 * 2 for n in m.shape)
        return m[:z, :y, :x].reshape(z // 2, 2, y // 2, 2, x // 2, 2).mean(axis=(1, 3, 5)) >= 0.5
    with step("5 micro-FE (real and synthetic)"):
        mb = binned(mask).astype(np.uint8)
        fe = run_fe_analysis(mb, 2 * vox / 1000.0, load_type="compression", applied_strain=a.strain, verbose=False)
        fs = run_fe_analysis(binned(syn).astype(np.uint8), 2 * vox / 1000.0, load_type="compression",
                             applied_strain=a.strain, verbose=False)
        res["fe"] = {"E_app_real_MPa": float(fe["apparent_modulus"]), "E_app_synthetic_MPa": float(fs["apparent_modulus"]),
                     "elements_real": int(fe["n_elements"]), "removed_voxels_real": int(fe.get("removed_voxels", 0))}
    with step("6 apply FE deformation to Scan2"):
        ub = fe_displacement_to_voxel_field(fe, mb, 2 * vox, extend="nearest")      # binned voxels
        u = np.stack([zoom(ub[d], 2, order=1) * 2.0 for d in range(3)])              # full voxels
        pad = [(0, s - n) for s, n in zip(s1.shape, u.shape[1:])]
        u = np.stack([np.pad(u[d], pad, mode="edge") for d in range(3)]).astype(np.float32)
        s2d = W.deform(s2, u)
    with step("7 DVC and comparison"):
        a1, a2 = W.equalise_contrast(s1), W.equalise_contrast(s2d)
        dv = run_dvc(a1, a2, block=a.block, step=a.block // 2)
        b0 = run_dvc(a1, W.equalise_contrast(s2), block=a.block, step=a.block // 2)     # rigid offset + noise
        Utrue, Etrue = grid_strain_of_field(u, dv.axes, dv.step)
        ok = np.all(np.isfinite(dv.u), axis=0) & np.all(np.isfinite(b0.u), axis=0)
        meas = dv.u - b0.u                                  # remove the scan-to-scan rigid offset
        err = (meas - Utrue)[:, ok]
        inner = ok.copy()
        inner[0], inner[-1] = False, False
        inner[:, 0], inner[:, -1] = False, False
        inner[:, :, 0], inner[:, :, -1] = False, False
        ez_m, ez_t = dv.strain["ezz"][inner], Etrue["ezz"][inner]
        good = np.isfinite(ez_m) & np.isfinite(ez_t)
        res["dvc"] = {
            "block": a.block, "blocks": int(ok.sum()),
            "true_rms_disp_vox": float(np.sqrt(np.mean(np.sum(Utrue[:, ok] ** 2, axis=0)))),
            "disp_rmse_vox": float(np.sqrt(np.mean(np.sum(err ** 2, axis=0)))),
            "ezz_true_mean": float(ez_t[good].mean()), "ezz_measured_mean": float(ez_m[good].mean()),
            "ezz_true_sd": float(ez_t[good].std()), "ezz_measured_sd": float(ez_m[good].std()),
            "ezz_rmse": float(np.sqrt(np.mean((ez_m[good] - ez_t[good]) ** 2))),
            "ezz_corr": float(np.corrcoef(ez_m[good], ez_t[good])[0, 1]),
        }
        # displacement agreement per component over the interior sub-volumes (reported in the paper
        # in place of local strain, which is noisier because it differentiates the displacement)
        for c, n in enumerate("zyx"):
            t_, m_ = Utrue[c][inner], meas[c][inner]
            g_ = np.isfinite(t_) & np.isfinite(m_)
            res["dvc"][f"u{n}"] = {"r": float(np.corrcoef(m_[g_], t_[g_])[0, 1]),
                                   "rmse_um": float(np.sqrt(np.mean((m_[g_] - t_[g_]) ** 2)) * vox),
                                   "range_true_um": float(np.ptp(t_[g_]) * vox)}
    with step("8 quantum bridge"):
        cubes = B.cut_cubes(mask.astype(np.uint8), 24, min_fraction=0.05)
        feats = [B.morphometric_features(c, vox) for _, c in cubes]       # once per cube
        X = np.array([[f[k] for k in B.MORPH_FEATURES] for f in feats])
        Z, info = B.reduce(X, "pca", 2)
        E, einfo = B.encode(Z, "angle")
        (out / "quantum_ready.zip").write_bytes(B.bridge_bundle([f"cube_{i:02d}" for i in range(len(cubes))],
                                                                ["real"] * len(cubes), X, B.MORPH_FEATURES,
                                                                Z, info, E, einfo, meta={"source": a.scan1}))
        res["bridge"] = {"cubes": len(cubes), "explained_variance_2": float(sum(info["explained_variance_ratio"])),
                         "qubits": einfo["qubits"]}
    TIMES["total"] = round(time.perf_counter() - t_all, 1)
    res["seconds"] = TIMES
    (out / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    y = s1.shape[1] // 2
    np.savez_compressed(out / "case_fields.npz", voxel_um=vox, scan_slice=s1[:, y, :], mask_slice=mask[:, y, :],
                        syn_slice=syn[:, y, :], u_true=Utrue, u_dvc=meas, inner=inner,
                        axes_z=np.asarray(dv.axes[0], float), axes_y=np.asarray(dv.axes[1], float),
                        axes_x=np.asarray(dv.axes[2], float), pcs=Z)
    from paper_figures import fig15
    fig15(out / "case_fields.npz", out / "fig_case_study.png")


if __name__ == "__main__":
    main()
