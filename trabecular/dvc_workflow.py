"""
trabecular.dvc_workflow
=======================
The digital volume correlation (DVC) step of the app, without Streamlit.

Two uses:

* **Known deformation test.** A displacement field is imposed on a volume
  (translation, uniform strain, smooth random field or an FE solution), the
  deformed volume is made by warping, and the DVC has to recover the field.
  Because the answer is known, the error is measured directly.
* **Two scans.** A reference and a deformed scan of the same specimen; the
  DVC measures displacement and strain between them.

The correlation itself is ``trabecular.dvc.recover_displacement``: local,
block-wise matching in the sense of Bay et al. (1999), with each block found
by upsampled phase correlation (Guizar-Sicairos et al. 2008, as implemented
in scikit-image), refined to sub-voxel precision by Gauss-Newton
(Lucas-Kanade) iterations on a cubic-spline interpolation, and cleaned with
the normalised median test (Westerweel and Scarano 2005). This is the same
core as the local DVC of open codes such as spam (Stamati et al. 2020),
which offer much more (shape functions, global DVC, meshes).

Conventions: volumes are (Z, Y, X); displacement grids are (3, nz, ny, nx)
in voxels with component 0 = z, 1 = y, 2 = x; strains are small-strain
tensor components (shear is tensor shear).
"""
from __future__ import annotations

import time

import numpy as np

from trabecular import dvc as _dvc
from trabecular.benchmark import COMPONENTS_E, COMPONENTS_U, run_dvc

FIELDS = {
    "translation": "Rigid translation",
    "uniform_strain": "Uniform strain",
    "smooth_random": "Smooth random field",
    "fe": "Micro-FE solution",
}

REFERENCES = [
    "Bay BK, Smith TS, Fyhrie DP, Saad M (1999). Digital volume correlation: "
    "three-dimensional strain mapping using X-ray tomography. Exp Mech 39:217-226.",
    "Guizar-Sicairos M, Thurman ST, Fienup JR (2008). Efficient subpixel image "
    "registration algorithms. Opt Lett 33:156-158.",
    "Westerweel J, Scarano F (2005). Universal outlier detection for PIV data. "
    "Exp Fluids 39:1096-1100.",
    "Stamati O, Ando E, Roubin E, et al. (2020). spam: software for practical "
    "analysis of materials. J Open Source Softw 5(51):2286.",
]


# ── Imposed fields ───────────────────────────────────────────────────────────

def imposed_field(kind: str, shape, translation=(0.0, 0.0, 0.0), axis: int = 0,
                  strain: float = -0.01, amplitude: float = 2.0, sigma: float = 8.0,
                  seed: int = 0) -> np.ndarray:
    """Known displacement field (3, *shape) in voxels.

    ``uniform_strain`` is centred on the middle of the volume, so the
    displacement stays small at the centre and largest at the faces.
    """
    S = tuple(int(n) for n in shape)
    if kind == "translation":
        u = np.zeros((3, *S))
        for d in range(3):
            u[d] = float(translation[d])
        return u
    if kind == "uniform_strain":
        u = _dvc.uniform_strain_field(S, int(axis), float(strain))
        u[int(axis)] -= float(strain) * (S[int(axis)] - 1) / 2.0
        return u
    if kind == "smooth_random":
        return _dvc.smooth_random_field(S, sigma=float(sigma), amplitude=float(amplitude),
                                        seed=int(seed))
    raise ValueError(f"unknown field {kind!r}; the FE field comes from fe_field()")


FE_FIELD_MAX_BONE_VOXELS = 60_000


def fe_field(mask, voxel_um: float, applied_strain: float = 0.02, amplify: float = 5.0,
             load_type: str = "compression", max_bone_voxels: int = FE_FIELD_MAX_BONE_VOXELS):
    """Displacement from a micro-FE solution on ``mask`` (voxels), and the FE result.

    Above ``max_bone_voxels`` the FE is solved on a copy binned by 2 (or 4),
    and its displacement is interpolated back to the full grid, as in the
    case study of the paper. The field stays smooth and known exactly, and
    the solve needs about an eighth of the memory. ``fe["binning"]`` gives
    the factor used.
    """
    from scipy.ndimage import zoom
    from trabecular.validation import make_fe_known_deformation
    m = np.asarray(mask).astype(np.uint8)
    f = 1
    while (np.count_nonzero(m) / f ** 3 > max_bone_voxels and f < 4
           and min(m.shape) // (2 * f) >= 16):
        f *= 2
    if f == 1:
        u, fe = make_fe_known_deformation(m, float(voxel_um), load_type=load_type,
                                          applied_strain=applied_strain, amplify=amplify)
        fe["binning"] = 1
        return u, fe
    nz, ny, nx = (n // f * f for n in m.shape)
    coarse = m[:nz, :ny, :nx].reshape(nz // f, f, ny // f, f, nx // f, f).mean(axis=(1, 3, 5))
    coarse = (coarse >= 0.5).astype(np.uint8)
    uc, fe = make_fe_known_deformation(coarse, float(voxel_um) * f, load_type=load_type,
                                       applied_strain=applied_strain, amplify=amplify)
    u = np.empty((3,) + m.shape, np.float32)
    for c in range(3):
        up = zoom(np.asarray(uc[c], np.float32), f, order=1) * f
        pad = [(0, max(0, n - s)) for n, s in zip(m.shape, up.shape)]
        u[c] = np.pad(up, pad, mode="edge")[:m.shape[0], :m.shape[1], :m.shape[2]]
    fe["binning"] = f
    return u, fe


def deform(reference, u) -> np.ndarray:
    """The deformed scan: reference warped by ``u`` (cubic, no holes)."""
    return _dvc.warp_volume(np.asarray(reference, float), u, order=3).astype(np.float32)


def equalise_contrast(volume, sigma: float = 6.0) -> np.ndarray:
    """Remove slow changes of brightness and contrast before correlation.

    Subtracts a Gaussian-smoothed copy (sigma in voxels) and divides by the
    local standard deviation over the same scale. Block matching weights each
    part of a block by its contrast, so a contrast that changes across the
    specimen (beam hardening, cupping, edge brightening) shifts the effective
    centre of every block towards the brighter side and biases the strain. On
    the spam neutron concrete scan this removed a 3.5% over-estimate of
    in-plane strain (1.046% read for 1.010%).
    """
    from scipy.ndimage import gaussian_filter
    v = np.asarray(volume, np.float32)
    hp = v - gaussian_filter(v, sigma)
    loc = np.sqrt(gaussian_filter(hp * hp, sigma))
    floor = 0.05 * float(np.median(loc)) + 1e-6
    return (hp / np.maximum(loc, floor)).astype(np.float32)


# ── Planning ─────────────────────────────────────────────────────────────────

def grid_shape(shape, block: int, step: int):
    return tuple(len(range(block // 2, int(n) - block // 2, step)) for n in shape)


def n_blocks(shape, block: int, step: int) -> int:
    return int(np.prod(grid_shape(shape, block, step)))


def check_pair(ref, defd, block: int):
    """Raise ValueError with a plain message if the pair cannot be correlated."""
    if np.ndim(ref) != 3 or np.ndim(defd) != 3:
        raise ValueError("Both scans must be 3D volumes.")
    if np.shape(ref) != np.shape(defd):
        raise ValueError(f"The scans have different sizes: {np.shape(ref)[::-1]} and "
                         f"{np.shape(defd)[::-1]} (X, Y, Z). Crop or register them first.")
    if min(np.shape(ref)) < block + 2:
        raise ValueError(f"The volume ({min(np.shape(ref))} voxels on its shortest side) "
                         f"is too small for {block}-voxel blocks.")


# ── Running ──────────────────────────────────────────────────────────────────

def analyse(ref, defd, block: int = 24, step: int = 12, mask=None, refine: bool = True,
            reject_outliers=True, voxel_um: float | None = None, u_true=None,
            equalise: bool = False) -> dict:
    """Run the DVC and summarise it.

    Returns a dict with the block grid (``axes``, ``u`` in voxels, NaN where a
    block was rejected), the strain grid, the dense field ``dense_u``, a
    ``summary`` of plain numbers and, when ``u_true`` is given, the errors
    against it.
    """
    check_pair(ref, defd, block)
    t0 = time.perf_counter()
    if equalise:
        ref, defd = equalise_contrast(ref), equalise_contrast(defd)
    res = run_dvc(ref, defd, block=block, step=step, mask=mask, refine=refine,
                  reject_outliers=reject_outliers)
    seconds = time.perf_counter() - t0
    dense = dense_field(res, np.shape(ref))

    total = int(np.prod(res.u.shape[1:]))
    ok = np.all(np.isfinite(res.u), axis=0)
    summary = {
        "shape_zyx": [int(n) for n in np.shape(ref)],
        "voxel_um": float(voxel_um) if voxel_um else None,
        "block_voxels": int(block), "step_voxels": int(step),
        "subvoxel_refinement": bool(refine), "outlier_test": str(reject_outliers),
        "contrast_equalised": bool(equalise),
        "blocks_total": total, "blocks_matched": int(ok.sum()),
        "seconds": round(seconds, 2),
    }
    for d, name in enumerate(COMPONENTS_U):
        v = res.u[d][ok]
        summary[f"mean_{name}_vox"] = float(v.mean()) if v.size else None
        summary[f"sd_{name}_vox"] = float(v.std()) if v.size else None
    mag = np.sqrt(np.sum(res.u ** 2, axis=0))[ok]
    summary["mean_magnitude_vox"] = float(mag.mean()) if mag.size else None
    for name in COMPONENTS_E:
        e = res.strain.get(name)
        if e is not None and np.isfinite(e).any():
            summary[f"mean_{name}"] = float(np.nanmean(e))
            summary[f"sd_{name}"] = float(np.nanstd(e))

    out = {"axes": res.axes, "u": res.u, "step": res.step, "strain": res.strain,
           "dense_u": dense, "summary": summary}
    if u_true is not None:
        out["errors"] = errors_against(res, u_true, voxel_um)
        summary.update({k: v for k, v in out["errors"].items() if not isinstance(v, np.ndarray)})
    return out


def dense_field(res, shape) -> np.ndarray:
    """Displacement on every voxel, linear between block centres (float32)."""
    from scipy.interpolate import RegularGridInterpolator
    from scipy.ndimage import distance_transform_edt
    S = tuple(int(n) for n in shape)
    out = np.zeros((3, *S), np.float32)
    if not np.isfinite(res.u).any() or min(res.u.shape[1:]) < 1:
        return out
    pts = np.indices(S).reshape(3, -1).T.astype(np.float32)
    for d in range(3):
        comp = res.u[d].copy()
        bad = ~np.isfinite(comp)
        if bad.all():
            continue
        if bad.any():
            idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
            comp = comp[tuple(idx)]
        axes = [np.asarray(a, float) for a in res.axes]
        if min(len(a) for a in axes) < 2:
            # a single plane of blocks: constant along that axis
            for k, a in enumerate(axes):
                if len(a) < 2:
                    axes[k] = np.array([a[0] - 1.0, a[0] + 1.0])
                    comp = np.concatenate([comp, comp], axis=k)
        f = RegularGridInterpolator(axes, comp, method="linear", bounds_error=False,
                                    fill_value=None)
        out[d] = f(pts).reshape(S).astype(np.float32)
    return out


def errors_against(res, u_true, voxel_um: float | None = None) -> dict:
    """Errors of the block grid against the known field at the block centres."""
    u_true = np.asarray(u_true, float)
    pts = res.points()
    true = reference_displacement(u_true, pts)                               # (n, 3)
    est = np.stack([res.u[d].ravel() for d in range(3)], axis=1)
    ok = np.all(np.isfinite(est), axis=1)
    if not ok.any():
        return {"rmse_vox": None}
    err = est[ok] - true[ok]
    mag = np.sqrt(np.sum(err ** 2, axis=1))
    true_mag = np.sqrt(np.sum(true[ok] ** 2, axis=1))
    out = {
        "rmse_vox": float(np.sqrt(np.mean(mag ** 2))),
        "median_error_vox": float(np.median(mag)),
        "p95_error_vox": float(np.percentile(mag, 95)),
        "bias_vox": [float(x) for x in err.mean(axis=0)],          # z, y, x
        "true_rms_vox": float(np.sqrt(np.mean(true_mag ** 2))),
        "true_at_points": true,
    }
    if voxel_um:
        out["rmse_um"] = out["rmse_vox"] * float(voxel_um)
    return out


def reference_displacement(u, pts, iters: int = 8) -> np.ndarray:
    """Displacement of the reference points ``pts`` (n, 3) under ``u``.

    ``deform`` maps backwards, deformed(x) = reference(x - u(x)), so ``u`` is
    given at positions in the deformed scan. The DVC measures where each
    reference point X has gone: U(X) with X + U(X) = x, that is
    U(X) = u(X + U(X)). Solved by fixed-point iteration; the difference from
    u(X) is of order u times its gradient (for a 2% strain it reaches a few
    hundredths of a voxel, and the measured strain is e / (1 - e)).
    """
    u = np.asarray(u, float)
    pts = np.asarray(pts, float)
    U = np.stack([_sample(u[d], pts) for d in range(3)], axis=1)
    for _ in range(int(iters)):
        U = np.stack([_sample(u[d], pts + U) for d in range(3)], axis=1)
    return U


def _sample(vol, pts):
    from scipy.ndimage import map_coordinates
    return map_coordinates(np.asarray(vol, float), pts.T, order=1, mode="nearest")


# ── Tables ───────────────────────────────────────────────────────────────────

def points_table(result: dict, voxel_um: float | None = None):
    """(header, rows) with one row per block: position, displacement, strains."""
    axes, u, strain = result["axes"], result["u"], result.get("strain", {})
    g = np.meshgrid(*axes, indexing="ij")
    pts = np.stack([a.ravel() for a in g], axis=1)
    cols = [pts[:, 0], pts[:, 1], pts[:, 2]] + [u[d].ravel() for d in range(3)]
    header = ["z_vox", "y_vox", "x_vox", "uz_vox", "uy_vox", "ux_vox"]
    if voxel_um:
        cols += [u[d].ravel() * float(voxel_um) for d in range(3)]
        header += ["uz_um", "uy_um", "ux_um"]
    for name in COMPONENTS_E:
        if name in strain:
            cols.append(np.asarray(strain[name]).ravel())
            header.append(name)
    true = result.get("errors", {}).get("true_at_points")
    if true is not None and len(true) == len(pts):
        cols += [true[:, 0], true[:, 1], true[:, 2]]
        header += ["uz_true_vox", "uy_true_vox", "ux_true_vox"]
    rows = np.column_stack(cols)
    return header, rows
