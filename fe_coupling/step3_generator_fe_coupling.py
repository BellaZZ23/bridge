"""
Step 3: Generator-to-FE Coupling
=================================
Connects the v15 zero-crossing generator to the micro-FE solver.
Generates a bone volume using the published generator, converts it
to a hex mesh, applies uniaxial compression, and validates.

This replaces the simplified inline GRF from step2 with your actual
v15.3 generator.

Usage:
    python step3_generator_fe_coupling.py

    # With custom parameters:
    python step3_generator_fe_coupling.py --bvtv 0.25 --xy 32 --z 16

    # Full-size volume (slower, needs more RAM):
    python step3_generator_fe_coupling.py --bvtv 0.33 --xy 64 --z 32
"""

import sys
import argparse
import functools
import time
import numpy as np
from pathlib import Path
from scipy.ndimage import label
from scipy.ndimage import generate_binary_structure

# ── Import the v15 generator ──
# Adjust this path if your repo structure differs
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from synthetic_trabecular_v15_morphometric_control import (
    make_isotropic_field,
    normalize,
    smooth_warp,
    calibrate_bvtv_by_zero_crossings,
    keep_largest_component,
    measure_all_morphometrics,
    local_thickness_map,
    microct_gray_solid,
    RidgeParams,
    GrayParams,
)


# ══════════════════════════════════════════════════════════════
# GENERATOR WRAPPER
# ══════════════════════════════════════════════════════════════

def generate_bone_volume(
    nx: int = 128,
    ny: int = 128,
    nz: int = 40,
    target_bvtv: float = 0.33,
    voxel_um: float = 39.0,
    base_sigma: float = 2.5,
    warp_amp: float = 1.2,
    warp_sigma: float = 12.0,
    close_iters: int = 3,
    min_component: int = 400,
    seed: int = 100,
    verbose: bool = True,
    measure: bool = True,
    aniso_ratio: float = 1.0,
    perforation: float = 0.0,
    perforation_scale: float = 2.0,
    smoothing: float = 0.35,
) -> dict:
    """
    Generate a synthetic trabecular bone volume using the v15.3
    zero-crossing generator.

    perforation (0 to about 0.4) punches holes in the walls: the fraction
    ``perforation`` of the volume where a second, independent Gaussian field
    (``perforation_scale`` times coarser than the first, stretched the same
    way) is highest is kept free of bone, and BV/TV is then matched as usual.
    Perforated walls turn plates into perforated plates and rods. Against the
    real vertebral cubes (aniso_ratio 2, close_iters 1, Tb.Th matched),
    perforation 0.15 at scale 2 with smoothing 0.8 raised Conn.D from 3.4 to
    6.3 /mm³ (real 7.7), brought DA, Tb.Sp and the transverse correlation
    length closer, and lowered the axial apparent modulus by about 9% (to 14%
    below real); 0.3 overshoots Conn.D (9.5) and loses about 20% of the
    stiffness (see scripts/compare_generators.py, ours_perf15 and ours_perf). 0 (the default) gives
    the original generator, drawn from the same random numbers.

    smoothing is the Gaussian sigma (voxels) used to round the binary walls
    at each step of the BV/TV search (0.35, the original value, only removes
    voxel steps). Larger values give smoother surfaces and a lower BS/BV.

    aniso_ratio stretches the Gaussian field along Z (1.0 = isotropic, the
    default). Real vertebral bone in this project is strongly oriented along
    Z; a ratio of about 2-3 brings the generator's degree of anisotropy and
    stiffness ratio towards it (see scripts/compare_generators.py).

    Returns a dict with:
        bone_mask:    np.ndarray (nx, ny, nz) binary bone mask
        morphometrics: dict with BV/TV, Tb.Th, Tb.N, Tb.Sp measurements
        calibration:  dict with wall_thickness, bvtv_got, etc.
        field:        np.ndarray the raw Gaussian field (for debugging)
        seed:         int the random seed used
    """
    shape = (nz, ny, nx)  # v15 uses (Z, Y, X) ordering
    rng = np.random.default_rng(seed)

    if verbose:
        print(f"Generating bone volume: {nx}x{ny}x{nz} voxels")
        print(f"  Target BV/TV: {target_bvtv:.3f}")
        print(f"  Voxel size: {voxel_um:.0f} um")
        print(f"  base_sigma={base_sigma}, warp_amp={warp_amp}")

    t0 = time.time()

    # Step 1: Create isotropic Gaussian random field
    field = make_isotropic_field(shape, rng, base_sigma, aniso_ratio)
    field = smooth_warp(field, rng, warp_sigma, warp_amp)
    field = normalize(field)
    if perforation > 0:
        field = perforate_field(field, shape, seed, base_sigma, aniso_ratio,
                                perforation, perforation_scale)

    # Step 2: Zero-crossing wall extraction (plate-dominant path)
    bone_mask, cal_info = calibrate_bvtv_by_zero_crossings(
        field,
        target_bvtv,
        close_iters=close_iters,
        min_component=min_component,
        round_sigma=float(smoothing),
    )

    # Step 3: Keep largest connected component
    bone_mask = keep_largest_component(bone_mask)

    t1 = time.time()

    # Step 4: Measure morphometrics (measure=False skips this slow step;
    # the Tb.Th calibration loop uses it and measures only what it needs)
    morphometrics = measure_all_morphometrics(bone_mask, voxel_um) if measure else {}

    if verbose and measure:
        print(f"  Generated in {t1-t0:.2f}s")
        print(f"  BV/TV: target={target_bvtv:.3f}, measured={morphometrics['BVTV']:.3f}")
        print(f"  Tb.Th (p50): {morphometrics['TbTh_um_p50']:.1f} um")
        print(f"  Tb.N: {morphometrics['TbN_per_mm']:.2f} /mm")
        print(f"  Tb.Sp (p50): {morphometrics['TbSp_um_p50']:.1f} um")
        print(f"  LCC fraction: {morphometrics['lcc_frac']:.3f}")
        print(f"  Components: {morphometrics['n_components']}")

    return {
        "bone_mask": bone_mask,  # shape (Z, Y, X), uint8 0/1
        "morphometrics": morphometrics,
        "calibration": cal_info,
        "field": field,
        "seed": seed,
        "aniso_ratio": float(aniso_ratio),
        "perforation": float(perforation),
        "perforation_scale": float(perforation_scale),
        "smoothing": float(smoothing),
        "shape_zyx": shape,
        "voxel_um": voxel_um,
    }


def perforate_field(field, shape, seed, base_sigma, aniso_ratio, fraction, scale):
    """Mark the fraction ``fraction`` of the volume where a second Gaussian
    field is highest as never-bone (|field| set very large there).

    The second field uses its own random numbers (seed + 7919), so the main
    field is unchanged and perforation 0 reproduces the original volumes.
    """
    import scipy.ndimage as _ndi
    rng2 = np.random.default_rng(int(seed) + 7919)
    s = float(base_sigma) * float(scale)
    a = float(aniso_ratio)
    g = rng2.normal(0, 1, size=shape).astype(np.float32)
    g = _ndi.gaussian_filter(g, sigma=s if a == 1.0 else (s * a, s, s))
    t = np.quantile(g, 1.0 - float(fraction))
    return np.where(g > t, np.float32(1e3), field).astype(np.float32)


def generate_bone_volume_calibrated(
    nx: int = 128,
    ny: int = 128,
    nz: int = 40,
    target_bvtv: float = 0.33,
    target_tbth_um: float = None,
    voxel_um: float = 39.0,
    base_sigma: float = 2.5,
    warp_amp: float = 1.2,
    warp_sigma: float = 12.0,
    close_iters: int = 3,
    min_component: int = 400,
    seed: int = 100,
    verbose: bool = True,
    max_iters: int = 8,
    tbth_tol_um: float = 10.0,
    aniso_ratio: float = 1.0,
    perforation: float = 0.0,
    perforation_scale: float = 2.0,
    smoothing: float = 0.35,
) -> dict:
    """
    Generate a bone volume with iterative Tb.Th calibration.

    If target_tbth_um is given, performs a bisection search on base_sigma
    to match the target trabecular thickness. BV/TV is calibrated at every
    iteration by the zero-crossing threshold.

    Tb.Th here is the MEAN sphere-fitting local thickness (the BoneJ
    definition), reported as ``TbTh_um_mean``. The reachable range depends on
    BV/TV and close_iters: with close_iters > 1 the morphological closing sets
    a thickness floor and base_sigma has little effect below it. Check
    ``tbth_converged`` in the result.

    Args:
        target_tbth_um: target mean trabecular thickness in microns.
                        If None, falls back to generate_bone_volume (no Tb.Th cal).
        tbth_tol_um:    acceptable error in Tb.Th (default ±10 µm).
        max_iters:      maximum bisection iterations.
        (all other args forwarded to generate_bone_volume)

    Returns:
        Same dict as generate_bone_volume, with extra keys:
            calibration_log:  list of {sigma, tbth_um} per iteration
            tbth_target_um:   the requested Tb.Th
            tbth_achieved_um: mean Tb.Th of the returned volume
            tbth_converged:   True if within tbth_tol_um of the target
    """
    if target_tbth_um is None:
        return generate_bone_volume(
            nx=nx, ny=ny, nz=nz, target_bvtv=target_bvtv,
            voxel_um=voxel_um, base_sigma=base_sigma,
            warp_amp=warp_amp, warp_sigma=warp_sigma,
            close_iters=close_iters,
            min_component=min_component, seed=seed, verbose=verbose,
            aniso_ratio=aniso_ratio, perforation=perforation,
            perforation_scale=perforation_scale, smoothing=smoothing,
        )

    # Bisection search: base_sigma controls Tb.Th
    # Higher sigma → thicker trabeculae, lower → thinner
    sigma_lo = 0.8
    sigma_hi = 6.0
    sigma_mid = base_sigma  # start from user's initial guess
    cal_log = []

    if verbose:
        print(f"Tb.Th calibration: target={target_tbth_um:.0f} µm, tol=±{tbth_tol_um:.0f} µm")

    best_result = None
    best_error = float('inf')

    for iteration in range(max_iters):
        result = generate_bone_volume(
            nx=nx, ny=ny, nz=nz, target_bvtv=target_bvtv,
            voxel_um=voxel_um, base_sigma=sigma_mid,
            warp_amp=warp_amp, warp_sigma=warp_sigma,
            close_iters=close_iters,
            min_component=min_component, seed=seed, verbose=False,
            aniso_ratio=aniso_ratio, perforation=perforation,
            perforation_scale=perforation_scale, smoothing=smoothing,
            measure=False,
        )

        _bone = result["bone_mask"].astype(bool)
        measured_tbth = (float(local_thickness_map(_bone)[_bone].mean()) * voxel_um
                         if _bone.any() else 0.0)
        error = measured_tbth - target_tbth_um
        cal_log.append({"sigma": round(sigma_mid, 3), "tbth_um": round(measured_tbth, 1)})

        if verbose:
            print(f"  iter {iteration}: sigma={sigma_mid:.3f} → Tb.Th={measured_tbth:.1f} µm "
                  f"(error={error:+.1f} µm)")

        if abs(error) < best_error:
            best_error = abs(error)
            best_result = result

        if abs(error) <= tbth_tol_um:
            if verbose:
                print(f"  Converged in {iteration + 1} iterations")
            break

        # Bisect: too thick → reduce sigma, too thin → increase sigma
        if error > 0:
            sigma_hi = sigma_mid
        else:
            sigma_lo = sigma_mid
        sigma_mid = 0.5 * (sigma_lo + sigma_hi)

    else:
        if verbose:
            print(f"  Did not converge after {max_iters} iterations, "
                  f"using best (error={best_error:.1f} µm)")

    # Full morphometrics once, on the volume that was kept
    best_result["morphometrics"] = measure_all_morphometrics(
        best_result["bone_mask"], voxel_um)
    best_result["calibration_log"]  = cal_log
    best_result["tbth_target_um"]   = float(target_tbth_um)
    best_result["tbth_achieved_um"] = float(best_result["morphometrics"]["TbTh_um_mean"])
    best_result["tbth_converged"]   = bool(best_error <= tbth_tol_um)
    return best_result


# ══════════════════════════════════════════════════════════════
# GRAYSCALE WRAPPER
# ══════════════════════════════════════════════════════════════

def generate_grayscale(bone_mask, seed=100, bone_mean=90.0, marrow_mean=15.0,
                       solid_fill_sigma=0.8, noise_sd=2.0, bg_tex_sd=0.5):
    """Generate synthetic micro-CT grayscale from a bone mask."""
    rng = np.random.default_rng(seed)
    gp = GrayParams(
        bone_mean=bone_mean,
        marrow_mean=marrow_mean,
        solid_fill_sigma=solid_fill_sigma,
        noise_sd=noise_sd,
        bg_tex_sd=bg_tex_sd,
    )
    return microct_gray_solid(bone_mask, gp, rng, br=2.0)


# ══════════════════════════════════════════════════════════════
# FE SOLVER (from step2, cleaned up)
# ══════════════════════════════════════════════════════════════

def bone_to_hex_mesh(bone_mask, voxel_size_mm):
    """
    Convert a binary bone mask to a hexahedral FE mesh.

    Args:
        bone_mask: np.ndarray (Z, Y, X) binary, 1=bone 0=marrow
        voxel_size_mm: float, voxel size in mm

    Returns:
        mesh: skfem MeshHex object
        n_elements: int
        n_nodes: int
    """
    from skfem import MeshHex

    nz, ny, nx = bone_mask.shape

    def node_index(i, j, k):
        return i + j * (nx + 1) + k * (nx + 1) * (ny + 1)

    # Bone voxels in (k, j, i) order, i.e. z slowest and x fastest.
    # bone_mask is (Z, Y, X); the mesh coordinates are (x, y, z).
    k, j, i = np.nonzero(np.asarray(bone_mask) == 1)

    # Corners in the usual VTK order (bottom face, then top face) ...
    elements = np.stack([
        node_index(i,   j,   k),
        node_index(i+1, j,   k),
        node_index(i+1, j+1, k),
        node_index(i,   j+1, k),
        node_index(i,   j,   k+1),
        node_index(i+1, j,   k+1),
        node_index(i+1, j+1, k+1),
        node_index(i,   j+1, k+1),
    ], axis=1).astype(np.int64)

    # ... reordered to scikit-fem's corner numbering. Passing the VTK order
    # directly gives twisted elements and the wrong stiffness.
    VTK_TO_SKFEM = [0, 4, 3, 1, 7, 5, 2, 6]
    elements = elements[:, VTK_TO_SKFEM]

    # Keep only the nodes that are used, renumbered in ascending order
    used_nodes, inverse = np.unique(elements, return_inverse=True)
    new_elements = inverse.reshape(elements.shape)
    kk, rem = np.divmod(used_nodes, (nx + 1) * (ny + 1))
    jj, ii = np.divmod(rem, nx + 1)
    new_coords = np.vstack([ii, jj, kk]).astype(float) * voxel_size_mm

    mesh = MeshHex(new_coords, new_elements.T)
    return mesh, len(elements), len(used_nodes)


def _limited(solve):
    """Apply the optional limits of a shared server (trabecular.fe.limits)."""
    @functools.wraps(solve)
    def run(bone_mask, *args, **kwargs):
        try:
            from trabecular.fe.limits import server_limits
        except ImportError:
            sys.path.insert(0, str(REPO_ROOT))
            from trabecular.fe.limits import server_limits
        with server_limits(bone_mask):
            return solve(bone_mask, *args, **kwargs)
    return run


@_limited
def run_fe_analysis(
    bone_mask,
    voxel_size_mm,
    load_type="compression",
    E_bone=18_000.0,
    nu=0.3,
    applied_strain=0.01,
    grayscale=None,
    verbose=True,
):
    """
    Run FE analysis on a bone volume with different load cases.

    Args:
        bone_mask:       np.ndarray (Z, Y, X) binary bone mask
        voxel_size_mm:   float, voxel size in mm
        load_type:       str, one of "compression", "tension", "torque"
        E_bone:          float, Young's modulus of bone tissue [MPa]
        nu:              float, Poisson's ratio
        applied_strain:  float, applied strain magnitude (or rotation angle
                         in radians for torque, default 0.01 rad ~ 0.57 deg)
        grayscale:       np.ndarray (Z, Y, X) uint8 or None. If provided,
                         maps greyscale intensity to per-element E using a
                         power law: E = E_bone * (intensity/bone_mean)^2
        verbose:         bool

    Returns dict with:
        displacement:      (ux, uy, uz) arrays at nodes
        strain_field:      dict with per-element strain components
        apparent_modulus:   float [MPa] (compression/tension) or None (torque)
        apparent_shear_mod: float [MPa] (torque only) or None
        voigt_bound:       float [MPa]
        reaction_force:    float [N]
        load_type:         str
        material_type:     str, "homogeneous" or "heterogeneous"
        mesh, basis, solution, solve_time, n_elements, n_nodes
    """
    from skfem import (
        Basis, ElementVector, ElementHex1, asm, solve, condense,
    )
    from skfem.models.elasticity import linear_elasticity, lame_parameters

    valid_loads = ("compression", "tension", "torque")
    if load_type not in valid_loads:
        raise ValueError(f"load_type must be one of {valid_loads}, got '{load_type}'")

    nz, ny, nx = bone_mask.shape
    bvtv = bone_mask.astype(bool).mean()

    if verbose:
        print(f"\nFE analysis [{load_type}]: {nx}x{ny}x{nz}, BV/TV={bvtv:.3f}")

    # Keep only the bone that joins the two loaded faces (face-connected);
    # floating or corner-linked pieces carry no load.
    try:
        from trabecular.fe.common import load_bearing_mask
    except ImportError:
        import sys as _sys
        _sys.path.insert(0, str(SCRIPT_DIR.parent))
        from trabecular.fe.common import load_bearing_mask
    bone_mask, n_removed = load_bearing_mask(bone_mask, axis=0)
    if verbose and n_removed:
        print(f"  removed {n_removed} voxels that carry no load ({bone_mask.sum()} kept)")

    # ── Build mesh (shared across all load cases) ──
    t0 = time.time()
    mesh, n_elem, n_nodes = bone_to_hex_mesh(bone_mask, voxel_size_mm)
    if verbose:
        print(f"  Mesh: {n_elem} elements, {n_nodes} nodes")

    lam, mu = lame_parameters(E_bone, nu)
    elem = ElementVector(ElementHex1())
    # Only the numbering of the unknowns is needed (the stiffness comes from
    # a reference element); a full scikit-fem basis for every element takes
    # several GB on a large volume.
    try:
        from trabecular.fe.common import NodalDofs
    except ImportError:
        import sys as _sys
        _sys.path.insert(0, str(SCRIPT_DIR.parent))
        from trabecular.fe.common import NodalDofs
    ib = NodalDofs(mesh, elem)
    if verbose:
        print(f"  DOFs: {ib.N}")

    # ── Assemble stiffness ──
    t1 = time.time()
    material_type = "homogeneous"

    try:
        from trabecular.fe.common import (
            assemble_elasticity, solve_linear, rect_torsion_constant)
    except ImportError:
        import sys as _sys
        _sys.path.insert(0, str(SCRIPT_DIR.parent))
        from trabecular.fe.common import (
            assemble_elasticity, solve_linear, rect_torsion_constant)

    E_per_elem = None
    if grayscale is not None:
        # Heterogeneous: every element gets its own modulus from the
        # greyscale of its voxel, E = E_bone * (I / mean bone I)^2, capped.
        material_type = "heterogeneous"
        bone = bone_mask.astype(bool)
        bone_voxels = np.asarray(grayscale)[bone]
        bone_mean = float(bone_voxels.mean()) if len(bone_voxels) > 0 else 90.0
        # Boolean indexing walks the volume in the same (k, j, i) order the
        # mesh builder uses, so value n belongs to element n.
        rho = np.maximum(bone_voxels.astype(float) / bone_mean, 0.01)
        E_per_elem = E_bone * np.minimum(rho, 1.5) ** 2

        if verbose:
            print(f"  Heterogeneous E: [{E_per_elem.min():.0f}, {E_per_elem.max():.0f}] MPa "
                  f"(bone_mean={bone_mean:.0f})")

    # All voxel elements are the same cube, so the stiffness matrix is built
    # from one reference element scaled by each element's modulus. This gives
    # the same matrix as scikit-fem's general assembly, far faster.
    K = assemble_elasticity(mesh, ib, nu,
                            E_bone if E_per_elem is None else E_per_elem)
    if K is None:
        E_eff = E_bone if E_per_elem is None else float(E_per_elem.mean())
        K = asm(linear_elasticity(*lame_parameters(E_eff, nu)), Basis(mesh, elem))
    t2 = time.time()
    if verbose:
        print(f"  Assembly: {t2-t1:.1f}s")
    t2 = time.time()
    if verbose:
        print(f"  Assembly: {t2-t1:.1f}s")

    # ── Geometric bounds ──
    x_min, x_max = mesh.p[0].min(), mesh.p[0].max()
    y_min, y_max = mesh.p[1].min(), mesh.p[1].max()
    z_min, z_max = mesh.p[2].min(), mesh.p[2].max()
    height = z_max - z_min
    width_x = x_max - x_min
    width_y = y_max - y_min
    cx = 0.5 * (x_min + x_max)  # centre x
    cy = 0.5 * (y_min + y_max)  # centre y
    tol = voxel_size_mm * 0.1

    # ── DOF sets for faces ──
    # Nodes on each face
    nodes_x0 = np.nonzero(mesh.p[0] < x_min + tol)[0]
    nodes_y0 = np.nonzero(mesh.p[1] < y_min + tol)[0]
    nodes_z0 = np.nonzero(mesh.p[2] < z_min + tol)[0]
    nodes_z1 = np.nonzero(mesh.p[2] > z_max - tol)[0]
    top_z_dofs = ib.node_dofs(nodes_z1, 2)

    # ── Apply BCs per load type ──
    x_prescribed = np.zeros(ib.N)
    dofs_D = []

    if load_type in ("compression", "tension"):
        # Symmetry BCs: ux=0 on x=0, uy=0 on y=0, uz=0 on z=0
        dofs_D.extend(ib.node_dofs(nodes_x0, 0))
        dofs_D.extend(ib.node_dofs(nodes_y0, 1))
        dofs_D.extend(ib.node_dofs(nodes_z0, 2))

        # Prescribed displacement on top face
        sign = -1.0 if load_type == "compression" else +1.0
        applied_disp = sign * applied_strain * height

        x_prescribed[top_z_dofs] = applied_disp
        dofs_D.extend(top_z_dofs)

        if verbose:
            print(f"  BCs: symmetry + {load_type} uz={applied_disp:.6f} mm on top")

    elif load_type == "torque":
        # Torque about the z-axis:
        #   Bottom face (z=0): fully fixed (ux=uy=uz=0)
        #   Top face (z=max): prescribed rotation about z-axis
        #     ux = -theta * (y - cy)
        #     uy = +theta * (x - cx)
        #     uz = 0  (no axial extension)
        theta = applied_strain  # reuse param as rotation angle [rad]

        # Bottom: fix all DOFs
        dofs_D.extend(ib.node_dofs(nodes_z0))

        # Top: prescribed rotation + fix uz
        top_node_indices = nodes_z1

        for ni in top_node_indices:
            xi, yi = mesh.p[0, ni], mesh.p[1, ni]
            # Find the DOF indices for this node
            ux_dof = ib.nodal_dofs[0][ni]
            uy_dof = ib.nodal_dofs[1][ni]
            uz_dof = ib.nodal_dofs[2][ni]

            x_prescribed[ux_dof] = -theta * (yi - cy)
            x_prescribed[uy_dof] = +theta * (xi - cx)
            x_prescribed[uz_dof] = 0.0

            dofs_D.extend([ux_dof, uy_dof, uz_dof])

        if verbose:
            print(f"  BCs: fixed bottom + torque theta={theta:.4f} rad ({np.degrees(theta):.2f} deg) on top")

    dofs_D = np.unique(np.array(dofs_D))
    if verbose:
        print(f"  Constrained DOFs: {len(dofs_D)}")

    # ── Solve ──
    t3 = time.time()
    f_ext = np.zeros(ib.N)
    K_c, f_c, x_c, I_free = condense(K, f_ext, x=x_prescribed, D=dofs_D)
    u = x_c.copy()
    from trabecular.fe.common import rigid_body_modes
    u[I_free] = solve_linear(K_c, f_c, near_null=rigid_body_modes(mesh.p, I_free))
    t4 = time.time()
    if verbose:
        print(f"  Solve: {t4-t3:.1f}s")

    # ── Extract nodal displacements ──
    ux = u[ib.nodal_dofs[0]]
    uy = u[ib.nodal_dofs[1]]
    uz = u[ib.nodal_dofs[2]]

    # ── Extract element strain fields ──
    strain_field = compute_element_strains(mesh, ib, u, verbose=verbose)

    # ── Compute apparent properties ──
    f_reaction = K @ u
    area_full = (nx * voxel_size_mm) * (ny * voxel_size_mm)
    E_voigt = bvtv * E_bone
    E_apparent = None
    G_apparent = None

    if load_type in ("compression", "tension"):
        reaction_z = np.sum(f_reaction[top_z_dofs])
        sigma_apparent = abs(reaction_z) / area_full
        E_apparent = sigma_apparent / applied_strain

        if verbose:
            print(f"\n  Results [{load_type}]:")
            print(f"    Apparent modulus: {E_apparent:.1f} MPa")
            print(f"    Voigt bound: {E_voigt:.1f} MPa")
            print(f"    E/E_voigt: {E_apparent/E_voigt:.3f}")
            print(f"    Voigt check: {'PASS' if E_apparent <= E_voigt * 1.01 else 'FAIL'}")

    elif load_type == "torque":
        # Compute torque from reaction forces on top face
        top_nodes = nodes_z1
        torque_z = 0.0
        for ni in top_nodes:
            fx = f_reaction[ib.nodal_dofs[0][ni]]
            fy = f_reaction[ib.nodal_dofs[1][ni]]
            xi, yi = mesh.p[0, ni] - cx, mesh.p[1, ni] - cy
            torque_z += xi * fy - yi * fx

        # Apparent shear modulus G = T L / (J theta), with J the Saint-Venant
        # torsion constant of the bounding rectangular cross-section. The
        # ends are held flat, which stiffens the result by a few per cent.
        J_approx = rect_torsion_constant(width_x, width_y)
        G_apparent = abs(torque_z) * height / (J_approx * theta) if theta > 0 and J_approx > 0 else 0.0
        G_voigt = E_voigt / (2 * (1 + nu))

        if verbose:
            print(f"\n  Results [torque]:")
            print(f"    Reaction torque: {torque_z:.6f} N.mm")
            print(f"    Approx shear modulus: {G_apparent:.1f} MPa")
            print(f"    Voigt shear bound: {G_voigt:.1f} MPa")

    total_time = t4 - t0
    if verbose:
        print(f"    Total time: {total_time:.1f}s")

    return {
        "displacement": (ux, uy, uz),
        "strain_field": strain_field,
        "apparent_modulus": E_apparent,
        "apparent_shear_modulus": G_apparent,
        "voigt_bound": E_voigt,
        "reaction_force": float(np.sum(f_reaction[top_z_dofs])),
        "applied_strain": applied_strain,
        "load_type": load_type,
        "bvtv": bvtv,
        "E_bone": E_bone,
        "material_type": material_type,
        "removed_voxels": int(n_removed),
        "mesh": mesh,
        "basis": ib,
        "solution": u,
        "solve_time": total_time,
        "n_elements": n_elem,
        "n_nodes": n_nodes,
    }


# Keep backward compatibility
def run_fe_compression(bone_mask, voxel_size_mm, **kwargs):
    """Backward-compatible wrapper for compression only."""
    return run_fe_analysis(bone_mask, voxel_size_mm, load_type="compression", **kwargs)


# ══════════════════════════════════════════════════════════════
# STRAIN FIELD EXTRACTION
# ══════════════════════════════════════════════════════════════

def compute_element_strains(mesh, basis, u, verbose=True):
    """
    Compute the strain tensor at each element centroid.

    Returns dict with arrays of shape (n_elements,):
        eps_xx, eps_yy, eps_zz:  normal strains
        eps_xy, eps_xz, eps_yz:  TENSOR shear strains, (du_i/dx_j + du_j/dx_i) / 2
                                 (engineering shear is twice this; the TechMesh
                                 solver uses the same convention)
        eps_von_mises:           von Mises equivalent strain, sqrt(2/3 e:e)
        eps_max_principal:       maximum principal strain
        centroids:               (n_elements, 3) element centroid coordinates
    """
    try:
        from trabecular.fe.common import equivalent_strain, max_principal_strain
    except ImportError:
        import sys as _sys
        _sys.path.insert(0, str(SCRIPT_DIR.parent))
        from trabecular.fe.common import equivalent_strain, max_principal_strain

    if verbose:
        print(f"  Computing element strains...")
    t0 = time.time()

    # Corner coordinates and displacements of every element: (n_elem, 8, 3)
    corners = mesh.p[:, mesh.t].transpose(2, 1, 0)
    u_nodes = np.stack([u[basis.nodal_dofs[0]],
                        u[basis.nodal_dofs[1]],
                        u[basis.nodal_dofs[2]]], axis=1)          # (n_nodes, 3)
    u_e = u_nodes[mesh.t.T]                                       # (n_elem, 8, 3)

    centroids = corners.mean(axis=1)                              # (n_elem, 3)

    # Each voxel element is an axis-aligned box. For a trilinear element the
    # shape-function gradient at the centroid is sign / (4 * edge length),
    # where sign says on which side of the centroid the corner lies. Using
    # the sign makes this independent of the order the corners are stored in.
    rel = corners - centroids[:, None, :]
    edge = 2.0 * np.abs(rel).max(axis=1)                          # (n_elem, 3)
    dN_dx = np.sign(rel) / (4.0 * edge[:, None, :])               # (n_elem, 8, 3)

    # Displacement gradient du_i/dx_j = sum_n u_n,i * dN_n/dx_j
    du_dx = np.einsum('eni,enj->eij', u_e, dN_dx)                 # (n_elem, 3, 3)

    eps_xx = du_dx[:, 0, 0].copy()
    eps_yy = du_dx[:, 1, 1].copy()
    eps_zz = du_dx[:, 2, 2].copy()
    eps_xy = 0.5 * (du_dx[:, 0, 1] + du_dx[:, 1, 0])
    eps_xz = 0.5 * (du_dx[:, 0, 2] + du_dx[:, 2, 0])
    eps_yz = 0.5 * (du_dx[:, 1, 2] + du_dx[:, 2, 1])

    eps_von_mises = equivalent_strain(eps_xx, eps_yy, eps_zz, eps_xy, eps_xz, eps_yz)
    eps_max_principal = max_principal_strain(eps_xx, eps_yy, eps_zz, eps_xy, eps_xz, eps_yz)

    t1 = time.time()
    if verbose:
        print(f"    Strain computation: {t1-t0:.2f}s")
        print(f"    eps_zz range: [{eps_zz.min():.6f}, {eps_zz.max():.6f}]")
        print(f"    von Mises range: [{eps_von_mises.min():.6f}, {eps_von_mises.max():.6f}]")

    return {
        "eps_xx": eps_xx, "eps_yy": eps_yy, "eps_zz": eps_zz,
        "eps_xy": eps_xy, "eps_xz": eps_xz, "eps_yz": eps_yz,
        "eps_von_mises": eps_von_mises,
        "eps_max_principal": eps_max_principal,
        "centroids": centroids,
    }


# ══════════════════════════════════════════════════════════════
# VISUALISATION
# ══════════════════════════════════════════════════════════════

def plot_results(bone_volume, fe_results, output_path=None):
    """Plot bone structure, displacement field, strain field, and summary."""
    import matplotlib.pyplot as plt

    bone_mask = bone_volume["bone_mask"]
    morph = bone_volume["morphometrics"]
    ux, uy, uz = fe_results["displacement"]
    strain = fe_results["strain_field"]
    mesh = fe_results["mesh"]
    load_type = fe_results["load_type"]
    nz, ny, nx = bone_mask.shape
    voxel_mm = bone_volume["voxel_um"] / 1000.0
    mid_z = nz // 2
    tol = voxel_mm * 0.1

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle(f"FE analysis: {load_type} | {nx}x{ny}x{nz} @ {bone_volume['voxel_um']:.0f}um",
                 fontsize=14, fontweight='bold')

    # Helper: map nodal values to a 2D slice
    def nodal_to_slice(values, mid_z_idx):
        out = np.full((nx, ny), np.nan)
        for n_idx in range(mesh.nvertices):
            x, y, z = mesh.p[:, n_idx]
            if abs(z - mid_z_idx * voxel_mm) < tol or abs(z - (mid_z_idx+1) * voxel_mm) < tol:
                i = int(round(x / voxel_mm))
                j = int(round(y / voxel_mm))
                if 0 <= i < nx and 0 <= j < ny:
                    if np.isnan(out[i, j]):
                        out[i, j] = values[n_idx]
        return out

    # Helper: map element centroid values to a 2D slice
    def element_to_slice(values, centroids, mid_z_mm):
        out = np.full((nx, ny), np.nan)
        z_range = voxel_mm * 0.6
        for e_idx in range(len(values)):
            cz = centroids[e_idx, 2]
            if abs(cz - mid_z_mm) < z_range:
                ci = int(round(centroids[e_idx, 0] / voxel_mm))
                cj = int(round(centroids[e_idx, 1] / voxel_mm))
                if 0 <= ci < nx and 0 <= cj < ny:
                    out[ci, cj] = values[e_idx]
        return out

    extent = [0, nx*voxel_mm, 0, ny*voxel_mm]
    mid_z_mm = (mid_z + 0.5) * voxel_mm

    # Row 1, Col 1: Bone structure
    ax = axes[0, 0]
    ax.imshow(bone_mask[mid_z].T, cmap='gray', origin='lower', extent=extent)
    ax.set_title(f'Bone structure (z={mid_z})')
    ax.set_xlabel('x [mm]'); ax.set_ylabel('y [mm]')

    # Row 1, Col 2: Displacement magnitude
    ax = axes[0, 1]
    disp_mag = nodal_to_slice(np.sqrt(ux**2 + uy**2 + uz**2), mid_z)
    im = ax.imshow(disp_mag.T, cmap='hot', origin='lower', extent=extent)
    ax.set_title('|u| displacement [mm]')
    ax.set_xlabel('x [mm]')
    plt.colorbar(im, ax=ax)

    # Row 1, Col 3: uz displacement
    ax = axes[0, 2]
    im = ax.imshow(nodal_to_slice(uz, mid_z).T, cmap='RdBu', origin='lower', extent=extent)
    ax.set_title('uz displacement [mm]')
    ax.set_xlabel('x [mm]')
    plt.colorbar(im, ax=ax)

    # Row 1, Col 4: ux displacement (shows lateral expansion / torsion)
    ax = axes[0, 3]
    im = ax.imshow(nodal_to_slice(ux, mid_z).T, cmap='RdBu', origin='lower', extent=extent)
    ax.set_title('ux displacement [mm]')
    ax.set_xlabel('x [mm]')
    plt.colorbar(im, ax=ax)

    # Row 2, Col 1: eps_zz (axial strain)
    ax = axes[1, 0]
    ezz = element_to_slice(strain["eps_zz"], strain["centroids"], mid_z_mm)
    im = ax.imshow(ezz.T, cmap='RdBu_r', origin='lower', extent=extent)
    ax.set_title('Axial strain (eps_zz)')
    ax.set_xlabel('x [mm]'); ax.set_ylabel('y [mm]')
    plt.colorbar(im, ax=ax)

    # Row 2, Col 2: von Mises strain
    ax = axes[1, 1]
    evm = element_to_slice(strain["eps_von_mises"], strain["centroids"], mid_z_mm)
    im = ax.imshow(evm.T, cmap='inferno', origin='lower', extent=extent)
    ax.set_title('von Mises strain')
    ax.set_xlabel('x [mm]')
    plt.colorbar(im, ax=ax)

    # Row 2, Col 3: max principal strain
    ax = axes[1, 2]
    emp = element_to_slice(strain["eps_max_principal"], strain["centroids"], mid_z_mm)
    im = ax.imshow(emp.T, cmap='magma', origin='lower', extent=extent)
    ax.set_title('Max principal strain')
    ax.set_xlabel('x [mm]')
    plt.colorbar(im, ax=ax)

    # Row 2, Col 4: Summary text
    ax = axes[1, 3]
    ax.axis('off')
    lines = [
        f"Load: {load_type}",
        f"{'─'*28}",
        f"BV/TV:    {morph['BVTV']:.3f}",
        f"Tb.Th:    {morph['TbTh_um_p50']:.1f} um",
        f"Tb.N:     {morph['TbN_per_mm']:.2f} /mm",
        f"LCC:      {morph['lcc_frac']:.3f}",
        f"{'─'*28}",
        f"Elements: {fe_results['n_elements']}",
        f"Nodes:    {fe_results['n_nodes']}",
        f"Time:     {fe_results['solve_time']:.1f}s",
        f"{'─'*28}",
    ]
    if load_type in ("compression", "tension"):
        lines += [
            f"E_app:    {fe_results['apparent_modulus']:.1f} MPa",
            f"E_voigt:  {fe_results['voigt_bound']:.1f} MPa",
            f"E/E_v:    {fe_results['apparent_modulus']/fe_results['voigt_bound']:.3f}",
            f"Voigt:    {'PASS' if fe_results['apparent_modulus'] <= fe_results['voigt_bound'] * 1.01 else 'FAIL'}",
        ]
    elif load_type == "torque":
        if fe_results['apparent_shear_modulus'] is not None:
            lines += [
                f"G_app:    {fe_results['apparent_shear_modulus']:.1f} MPa",
                f"Theta:    {np.degrees(fe_results['applied_strain']):.2f} deg",
            ]
    lines += [
        f"{'─'*28}",
        f"eps_zz:   [{strain['eps_zz'].min():.5f}, {strain['eps_zz'].max():.5f}]",
        f"von Mises:[{strain['eps_von_mises'].min():.5f}, {strain['eps_von_mises'].max():.5f}]",
    ]
    ax.text(0.05, 0.95, '\n'.join(lines), transform=ax.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace')

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"\nFigure saved: {output_path}")
    plt.close()


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Generator-FE coupling")
    parser.add_argument("--bvtv", type=float, default=0.30)
    parser.add_argument("--xy", type=int, default=32)
    parser.add_argument("--z", type=int, default=16)
    parser.add_argument("--voxel-um", type=float, default=39.0)
    parser.add_argument("--base-sigma", type=float, default=2.5)
    parser.add_argument("--warp-amp", type=float, default=1.2)
    parser.add_argument("--warp-sigma", type=float, default=12.0)
    parser.add_argument("--E-bone", type=float, default=18000.0)
    parser.add_argument("--nu", type=float, default=0.3)
    parser.add_argument("--strain", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--load", type=str, default="all",
                        choices=["compression", "tension", "torque", "all"])
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    print("=" * 60)
    print("GENERATOR-FE COUPLING (v15.3 -> scikit-fem)")
    print("=" * 60)

    # Step 1: Generate bone volume (once)
    vol = generate_bone_volume(
        nx=args.xy, ny=args.xy, nz=args.z,
        target_bvtv=args.bvtv,
        voxel_um=args.voxel_um,
        base_sigma=args.base_sigma,
        warp_amp=args.warp_amp,
        warp_sigma=args.warp_sigma,
        seed=args.seed,
    )

    # Step 2: Run FE for each load case
    voxel_mm = args.voxel_um / 1000.0
    load_cases = ["compression", "tension", "torque"] if args.load == "all" else [args.load]
    out_dir = Path(args.output_dir) if args.output_dir else SCRIPT_DIR

    all_results = {}
    for lc in load_cases:
        print(f"\n{'─'*60}")
        strain_val = args.strain if lc != "torque" else args.strain  # radians for torque
        fe = run_fe_analysis(
            vol["bone_mask"],
            voxel_size_mm=voxel_mm,
            load_type=lc,
            E_bone=args.E_bone,
            nu=args.nu,
            applied_strain=strain_val,
        )
        all_results[lc] = fe

        out_path = str(out_dir / f"results_{lc}.png")
        plot_results(vol, fe, output_path=out_path)

    # Step 3: Print comparison summary
    print(f"\n{'='*60}")
    print("SUMMARY — all load cases")
    print(f"{'='*60}")
    print(f"  Generator: v15.3 zero-crossing")
    print(f"  Volume: {args.xy}x{args.xy}x{args.z} at {args.voxel_um} um")
    print(f"  BV/TV: {vol['morphometrics']['BVTV']:.3f} (target {args.bvtv:.3f})")
    print()
    for lc, fe in all_results.items():
        s = fe["strain_field"]
        if lc in ("compression", "tension"):
            print(f"  {lc:>12}: E_app={fe['apparent_modulus']:.1f} MPa | "
                  f"E/E_voigt={fe['apparent_modulus']/fe['voigt_bound']:.3f} | "
                  f"eps_zz=[{s['eps_zz'].min():.5f}, {s['eps_zz'].max():.5f}] | "
                  f"von Mises max={s['eps_von_mises'].max():.5f}")
        elif lc == "torque":
            print(f"  {lc:>12}: G_app={fe['apparent_shear_modulus']:.1f} MPa | "
                  f"theta={np.degrees(fe['applied_strain']):.2f} deg | "
                  f"eps_xy=[{s['eps_xy'].min():.5f}, {s['eps_xy'].max():.5f}] | "
                  f"von Mises max={s['eps_von_mises'].max():.5f}")


if __name__ == "__main__":
    main()