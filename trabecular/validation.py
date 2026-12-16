"""
trabecular.validation
=====================
FE-driven validation loop: use the micro-FE solver as a physically-real
known-deformation source for the DVC round-trip test.

The FE solver (trabecular.fe.coupling.run_fe_analysis) returns nodal
displacements in mm at mesh corners. This module converts them to a dense
voxel displacement field (ndim, *bone_mask.shape) in VOXEL units, so
trabecular.dvc can warp a volume by a REAL FE deformation, recover the
field with phase-correlation DVC, and score recovered-vs-known.

Axis mapping (convention)
--------------------------
bone_mask shape = (nz, ny, nx) = (axis0=Z, axis1=Y, axis2=X)
FE gives ux (X), uy (Y), uz (Z) at nodes, in mm.
Dense field u[0]=uz (Z-disp), u[1]=uy (Y-disp), u[2]=ux (X-disp), in voxels.

Status of the headline figure
-----------------------------
An FE-driven round-trip RMSE of about 0.27 voxels (128×128×40 volume,
applied_strain=0.02, amplify=5.0) was quoted before October 2026. It was
produced while the FE solver applied the wrong boundary conditions and the
DVC returned displacements with the wrong sign, so it should not be cited.

With both fixed, the same settings gave 1.8-2.0 voxels while the known field
was zero in the marrow and the DVC filled the dense field by nearest
neighbour; 0.61-0.68 voxels with the field extended into the marrow and the
dense field interpolated linearly; and, with sub-voxel refinement and the
normalised median outlier test added to the DVC, 0.43 and 0.44 voxels for
seeds 7 and 42. Since the generator was corrected to stop leaving an empty
layer of marrow around the volume (bone now reaches the faces, where DVC is
hardest), the current figures are 0.48 and 0.50 voxels for seeds 7 and 42,
on fields of about 3.3-3.5 voxels RMS (4.8 voxels at most).
"""
from __future__ import annotations
import numpy as np


def fe_displacement_to_voxel_field(
    fe_result: dict,
    bone_mask: np.ndarray,
    voxel_um: float,
    extend: str = "nearest",
) -> np.ndarray:
    """
    Convert FE nodal displacements (mm, at mesh corners) to a dense
    voxel-centre field of shape (3, nz, ny, nx) in VOXEL units.

    Parameters
    ----------
    fe_result  : dict returned by run_fe_analysis() or run_techmesh_analysis()
    bone_mask  : (nz, ny, nx) binary mask used to generate the mesh
    voxel_um   : voxel size in microns
    extend     : what the field is outside bone, where the FE has no nodes
                 "nearest" -- (default) the displacement of the nearest bone
                              node, so the marrow moves with the bone around it
                 "zero"    -- no displacement (the behaviour before October
                              2026); bone then slides against a static
                              background inside each DVC block

    Returns
    -------
    u : (3, nz, ny, nx) float64, displacement in voxel units
        u[0] = Z displacement, u[1] = Y displacement, u[2] = X displacement
    """
    mesh     = fe_result["mesh"]
    ux, uy, uz = fe_result["displacement"]   # per node, mm
    voxel_mm = voxel_um / 1000.0
    nz, ny, nx = bone_mask.shape

    P  = np.asarray(mesh.p, float)                    # (3, n_nodes): x,y,z in mm
    ci = np.round(P[0] / voxel_mm).astype(int)        # x → i  (0..nx)
    cj = np.round(P[1] / voxel_mm).astype(int)        # y → j  (0..ny)
    ck = np.round(P[2] / voxel_mm).astype(int)        # z → k  (0..nz)
    ok = (ci >= 0) & (ci <= nx) & (cj >= 0) & (cj <= ny) & (ck >= 0) & (ck <= nz)

    # Corner grids in VOXEL units: (component, k, j, i)
    Uc = np.full((3, nz+1, ny+1, nx+1), np.nan, dtype=float)
    Uc[0, ck[ok], cj[ok], ci[ok]] = uz[ok] / voxel_mm   # axis0 = Z
    Uc[1, ck[ok], cj[ok], ci[ok]] = uy[ok] / voxel_mm   # axis1 = Y
    Uc[2, ck[ok], cj[ok], ci[ok]] = ux[ok] / voxel_mm   # axis2 = X
    if extend == "nearest" and np.isnan(Uc[0]).any() and np.isfinite(Uc[0]).any():
        from scipy.ndimage import distance_transform_edt
        idx = distance_transform_edt(np.isnan(Uc[0]), return_distances=False,
                                     return_indices=True)
        Uc = Uc[(slice(None),) + tuple(idx)]
    elif extend not in ("zero", "nearest"):
        raise ValueError(f"extend must be 'zero' or 'nearest', got {extend!r}")
    Uc = np.nan_to_num(Uc, nan=0.0)

    # Average the 8 corners of each cell → voxel-centre field (3, nz, ny, nx)
    U = (
        Uc[:, :-1, :-1, :-1] + Uc[:, 1:, :-1, :-1] +
        Uc[:, :-1, 1:, :-1]  + Uc[:, :-1, :-1, 1:] +
        Uc[:, 1:, 1:, :-1]   + Uc[:, 1:, :-1, 1:]  +
        Uc[:, :-1, 1:, 1:]   + Uc[:, 1:, 1:, 1:]
    ) / 8.0
    return U


def make_fe_known_deformation(
    bone_mask: np.ndarray,
    voxel_um: float,
    load_type: str = "compression",
    applied_strain: float = 0.02,
    E_bone: float = 18000.0,
    nu: float = 0.3,
    amplify: float = 1.0,
    verbose: bool = False,
    extend: str = "nearest",
):
    """
    Run FE and return a dense voxel displacement field as the "known" deformation.

    Parameters
    ----------
    bone_mask     : (nz, ny, nx) binary mask
    voxel_um      : voxel size in microns
    load_type     : "compression" | "tension" | "torque"
    applied_strain: axial strain applied (0.02 = 2% compression)
    E_bone        : Young's modulus in MPa
    nu            : Poisson ratio
    amplify       : scale the displacement field (keeps shape, raises magnitude
                    above the sub-voxel noise floor for DVC recovery testing)
    verbose       : print FE progress

    Returns
    -------
    u_true : (3, nz, ny, nx) displacement field in VOXEL units
    fe     : raw FE result dict (contains mesh, strain_field, apparent_modulus …)
    """
    from trabecular.fe.coupling import run_fe_analysis
    fe = run_fe_analysis(
        bone_mask, voxel_um / 1000.0,
        load_type=load_type, E_bone=E_bone,
        applied_strain=applied_strain, verbose=verbose,
    )
    u = fe_displacement_to_voxel_field(fe, bone_mask, voxel_um, extend=extend) * amplify
    return u, fe


def run_validation_loop(
    bone_mask: np.ndarray,
    voxel_um: float,
    load_type: str = "compression",
    applied_strain: float = 0.02,
    amplify: float = 5.0,
    block: int = 24,
    step: int = 12,
    verbose: bool = True,
    extend: str = "nearest",
    fill: str = "linear",
) -> dict:
    """
    Full FE-driven validation round-trip:
      1. Generate known FE displacement field u_true
      2. Warp a synthetic volume by u_true
      3. Recover displacement with phase-correlation DVC
      4. Score recovered vs known → RMSE

    Parameters
    ----------
    bone_mask     : (nz, ny, nx) binary mask
    voxel_um      : voxel size in microns
    load_type     : FE boundary condition type
    applied_strain: FE applied strain magnitude
    amplify       : scale u_true so DVC recovery is non-trivial
    block         : DVC block size in voxels
    step          : DVC step size in voxels
    verbose       : print progress

    Returns
    -------
    dict with keys:
        rmse_voxels, rmse_um, n_blocks_matched,
        u_true, u_recovered, fe_result
    """
    from trabecular.fe.coupling import generate_grayscale
    from trabecular.dvc import warp_volume, recover_displacement, displacement_rmse

    if verbose:
        print("Validation loop: generating FE field...")
    u_true, fe = make_fe_known_deformation(
        bone_mask, voxel_um,
        load_type=load_type, applied_strain=applied_strain,
        amplify=amplify, verbose=verbose, extend=extend,
    )

    if verbose:
        print("Generating synthetic grayscale reference volume...")
    ref = generate_grayscale(bone_mask, seed=0).astype(float)

    if verbose:
        print("Warping volume by FE field...")
    defd = warp_volume(ref, u_true)

    if verbose:
        print("Recovering displacement with phase-correlation DVC...")
    centers, disps, dense_u = recover_displacement(
        ref, defd, block=block, step=step, mask=bone_mask, fill=fill,
    )

    scores = displacement_rmse(u_true, dense_u, mask=bone_mask, voxel_um=voxel_um)

    if verbose:
        print(f"RMSE: {scores['rmse_voxels']:.3f} voxels "
              f"({scores.get('rmse_um', 0):.1f} µm) | "
              f"blocks matched: {len(centers)}")

    return {
        "rmse_voxels":      scores["rmse_voxels"],
        "rmse_um":          scores.get("rmse_um"),
        "n_blocks_matched": len(centers),
        "u_true":           u_true,
        "u_recovered":      dense_u,
        "fe_result":        fe,
    }
