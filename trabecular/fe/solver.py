"""
trabecular.fe.solver
====================
TechMesh FE solver — linear elastic tetrahedral FE using scikit-fem.

Replaces the slower voxel hex-mesh solver for large volumes. Uses Kuhn
subdivision (6 tets per bone voxel) to build a conforming tetrahedral mesh
directly from the binary mask, then solves the linear elastic system with
scikit-fem's sparse assembler.

Notes
-----
- Ends are fully clamped (the voxel solver uses frictionless ends), so the
  two solvers do not give the same apparent modulus for the same volume.
- With a grayscale volume, every element gets its own Young's modulus.
- Shear strains are tensor shear; the von Mises value is the standard
  equivalent strain (see trabecular.fe.common).
- Returns the same dict structure as run_fe_analysis().

Usage
-----
    from trabecular.fe.solver import run_techmesh_analysis

    result = run_techmesh_analysis(
        bone_mask,          # (nz, ny, nx) uint8
        voxel_mm=0.05,
        load_type="compression",
        E_bone=18000.0,
        nu=0.3,
        applied_strain=0.01,
        grayscale=None,     # optional (nz, ny, nx) uint8 for heterogeneous E
        verbose=True,
    )
    # result keys: displacement, strain_field, apparent_modulus, voigt_bound,
    #              n_elements, solve_time, mesh, load_type, solver="techmesh", ...

Dependencies
------------
    pip install scikit-fem
"""

import functools
import numpy as np
import time
import warnings

try:
    from skfem import MeshTet, Basis, ElementVector, ElementTetP1, asm
    from skfem.models.elasticity import linear_elasticity, lame_parameters
    from skfem.utils import condense, solve
    HAS_SKFEM = True
except ImportError:
    HAS_SKFEM = False

from trabecular.fe.common import (
    NodalDofs, rigid_body_modes, solve_linear, assemble_elasticity, equivalent_strain,
    max_principal_strain, rect_torsion_constant,
)


# ── Mesh builder ─────────────────────────────────────────────────────────────

def build_voxel_tet_mesh(mask: np.ndarray, voxel_mm: float):
    """
    Build a conforming tetrahedral mesh from a binary bone mask.

    Uses Kuhn subdivision: each bone voxel cube → 6 tetrahedra.
    Only bone voxels (mask > 0) are meshed. Unused nodes are removed.

    Parameters
    ----------
    mask      : (nz, ny, nx) uint8 binary bone mask
    voxel_mm  : voxel edge length in mm

    Returns
    -------
    MeshTet with p[0]=x, p[1]=y, p[2]=z coordinates in mm
    """
    if not HAS_SKFEM:
        raise ImportError("scikit-fem not installed. Run: pip install scikit-fem")

    nz, ny, nx = mask.shape

    # Kuhn's subdivision: 6 tets per cube
    kuhn = np.array([[0,1,3,7],[0,1,5,7],[0,2,3,7],
                     [0,2,6,7],[0,4,5,7],[0,4,6,7]])

    corners = np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0],
                        [0,0,1],[1,0,1],[0,1,1],[1,1,1]])

    def nid(ix, iy, iz):
        return iz * (ny+1) * (nx+1) + iy * (nx+1) + ix

    iz_v, iy_v, ix_v = np.where(mask > 0)
    n_bone = len(iz_v)

    if n_bone == 0:
        raise ValueError("Empty bone mask — no voxels to mesh.")

    c_ids = np.array([
        nid(ix_v + d[0], iy_v + d[1], iz_v + d[2])
        for d in corners
    ]).T  # (n_bone, 8)

    tets = c_ids[:, kuhn].reshape(-1, 4)  # (n_bone*6, 4)

    iz_n, iy_n, ix_n = np.mgrid[0:nz+1, 0:ny+1, 0:nx+1]
    all_nodes = np.column_stack([
        ix_n.ravel() * voxel_mm,
        iy_n.ravel() * voxel_mm,
        iz_n.ravel() * voxel_mm,
    ])

    used, inverse = np.unique(tets, return_inverse=True)
    tets_r  = inverse.reshape(-1, 4)
    nodes_r = all_nodes[used]

    return MeshTet(nodes_r.T, tets_r.T)


# ── Heterogeneous E from grayscale ───────────────────────────────────────────

def grayscale_to_element_E(grayscale: np.ndarray, mask: np.ndarray,
                            mesh, E_max: float = 18000.0,
                            E_min: float = 100.0, n: float = 2.0) -> np.ndarray:
    """
    Map grayscale intensity to per-element Young's modulus via power law:
        E = E_max * (I / I_max)^n

    Parameters
    ----------
    grayscale : (nz, ny, nx) uint8 grayscale volume
    mask      : (nz, ny, nx) uint8 binary mask
    mesh      : MeshTet from build_voxel_tet_mesh
    E_max     : Young's modulus of fully mineralised bone (MPa)
    E_min     : Minimum modulus (MPa)
    n         : Power law exponent (default 2.0 for trabecular bone)

    Returns
    -------
    E_elem : (nelements,) float64 array of per-element E values
    """
    nz, ny, nx = grayscale.shape
    gray_norm = grayscale.astype(np.float32) / 255.0

    centroids = mesh.p[:, mesh.t].mean(axis=1).T  # (nelements, 3)
    x_unique = np.unique(np.round(mesh.p[0], 6))
    voxel_mm_est = float(np.median(np.diff(x_unique))) if len(x_unique) > 1 else 0.05

    ix = np.clip((centroids[:, 0] / voxel_mm_est).astype(int), 0, nx-1)
    iy = np.clip((centroids[:, 1] / voxel_mm_est).astype(int), 0, ny-1)
    iz = np.clip((centroids[:, 2] / voxel_mm_est).astype(int), 0, nz-1)

    intensity = gray_norm[iz, iy, ix]
    E_elem = np.clip(E_max * (intensity ** n), E_min, E_max)
    return E_elem.astype(np.float64)


# ── Strain extraction ────────────────────────────────────────────────────────

def extract_element_strains(mesh, u_nodal: np.ndarray) -> dict:
    """
    Extract element-averaged strain tensor components from nodal displacements.

    Returns dict with keys: eps_xx, eps_yy, eps_zz, eps_xy, eps_xz, eps_yz,
                             eps_von_mises, eps_max_principal, centroids
    """
    ne = mesh.nelements
    u  = u_nodal.reshape(-1, 3)
    t  = mesh.t.T   # (ne, 4)
    p  = mesh.p.T   # (nv, 3)

    tet_p = p[t]    # (ne, 4, 3)
    tet_u = u[t]    # (ne, 4, 3)

    dN_ref = np.array([[-1.,-1.,-1.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    J = (tet_p[:, 1:, :] - tet_p[:, 0:1, :]).transpose(0, 2, 1)   # (ne,3,3)

    try:
        J_inv = np.linalg.inv(J)
    except np.linalg.LinAlgError:
        J_inv = np.zeros_like(J)
        for e in range(ne):
            try:
                J_inv[e] = np.linalg.inv(J[e])
            except np.linalg.LinAlgError:
                pass

    # J[e][a, b] = d(x_a)/d(xi_b), so dN_phys[e] = dN_ref @ inv(J[e])
    dN    = np.einsum('ij,ejk->eik', dN_ref, J_inv)      # (ne,4,3)
    gradu = np.einsum('eik,eij->ekj', tet_u, dN)          # (ne,3,3)
    eps   = 0.5 * (gradu + gradu.transpose(0, 2, 1))      # (ne,3,3)

    eps_xx = eps[:,0,0]; eps_yy = eps[:,1,1]; eps_zz = eps[:,2,2]
    eps_xy = eps[:,0,1]; eps_xz = eps[:,0,2]; eps_yz = eps[:,1,2]

    # Shear components are tensor shear. Both measures are computed for
    # every element (the principal strain used to be computed for about a
    # thousand elements and interpolated by element number for the rest).
    eps_vm    = equivalent_strain(eps_xx, eps_yy, eps_zz, eps_xy, eps_xz, eps_yz)
    eps_princ = max_principal_strain(eps_xx, eps_yy, eps_zz, eps_xy, eps_xz, eps_yz)

    return {
        "eps_xx": eps_xx, "eps_yy": eps_yy, "eps_zz": eps_zz,
        "eps_xy": eps_xy, "eps_xz": eps_xz, "eps_yz": eps_yz,
        "eps_von_mises": eps_vm, "eps_max_principal": eps_princ,
        "centroids": tet_p.mean(axis=1),
    }


# ── Main solver ──────────────────────────────────────────────────────────────

def _limited(solve):
    """Apply the optional limits of a shared server (trabecular.fe.limits)."""
    @functools.wraps(solve)
    def run(bone_mask, *args, **kwargs):
        from trabecular.fe.limits import server_limits
        with server_limits(bone_mask):
            return solve(bone_mask, *args, **kwargs)
    return run


@_limited
def run_techmesh_analysis(
    bone_mask: np.ndarray,
    voxel_mm: float = 0.05,
    load_type: str = "compression",
    E_bone: float = 18000.0,
    nu: float = 0.3,
    applied_strain: float = 0.01,
    grayscale: np.ndarray = None,
    E_min: float = 100.0,
    E_power: float = 2.0,
    verbose: bool = True,
) -> dict:
    """
    Run linear elastic FE analysis using the TechMesh (scikit-fem) solver.

    Drop-in replacement for run_fe_analysis(). Returns the same dict structure.

    Parameters
    ----------
    bone_mask      : (nz, ny, nx) uint8 binary mask
    voxel_mm       : voxel edge length in mm
    load_type      : "compression" | "tension" | "torque"
    E_bone         : Young's modulus (MPa)
    nu             : Poisson ratio
    applied_strain : axial strain (compression/tension) or rotation in radians
    grayscale      : optional (nz, ny, nx) uint8 for heterogeneous E
    E_min          : minimum E for heterogeneous case (MPa)
    E_power        : power law exponent for density–stiffness mapping
    verbose        : print progress

    Returns
    -------
    dict with keys:
        displacement, strain_field, apparent_modulus, apparent_shear_modulus,
        voigt_bound, n_elements, n_nodes, solve_time, total_time,
        mesh, load_type, applied_strain, BV_TV, E_bone, E_elem, solver
    """
    if not HAS_SKFEM:
        raise ImportError("scikit-fem not installed. Run: pip install scikit-fem")

    t_total = time.time()
    nz, ny, nx = bone_mask.shape
    BV_TV = float(np.asarray(bone_mask).astype(bool).mean())
    # Only bone joining the two loaded faces carries load (see
    # trabecular.fe.common.load_bearing_mask); the rest only adds unknowns.
    from trabecular.fe.common import load_bearing_mask
    bone_mask, n_removed = load_bearing_mask(bone_mask, axis=0)
    if verbose and n_removed:
        print(f"[TechMesh] removed {n_removed} voxels that carry no load")

    if verbose:
        print(f"[TechMesh] Mask: {nx}×{ny}×{nz}, BV/TV={BV_TV:.3f}")

    # 1. Build mesh
    if verbose:
        print("[TechMesh] Building voxel-tet mesh (Kuhn subdivision)...")
    t0   = time.time()
    mesh = build_voxel_tet_mesh(bone_mask, voxel_mm)
    if verbose:
        print(f"[TechMesh] Mesh: {mesh.nvertices} nodes, "
              f"{mesh.nelements} elements ({time.time()-t0:.1f}s)")

    # 2. Basis and assembly
    # Only the numbering of the unknowns is needed (three per node), which
    # keeps memory down on large volumes.
    basis = NodalDofs(mesh, ElementVector(ElementTetP1()))
    if verbose:
        print(f"[TechMesh] DOFs: {basis.N}")

    if grayscale is not None:
        if verbose:
            print("[TechMesh] Computing heterogeneous E from grayscale...")
        E_elem = grayscale_to_element_E(
            grayscale, bone_mask, mesh,
            E_max=E_bone, E_min=E_min, n=E_power,
        )
        if verbose:
            print(f"[TechMesh] E range: [{E_elem.min():.0f}, {E_elem.max():.0f}] MPa")
    else:
        E_elem = None

    # Each voxel gives the same six tetrahedra, so the stiffness matrix is
    # built from six reference elements, each scaled by its own modulus.
    t0 = time.time()
    K = assemble_elasticity(mesh, basis, nu,
                            E_bone if E_elem is None else E_elem, n_shapes=6)
    if K is None:
        # Unexpected mesh layout: use scikit-fem's general assembly, which
        # can only take one modulus for the whole mesh.
        E_eff = E_bone if E_elem is None else float(np.mean(E_elem))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            K = asm(linear_elasticity(*lame_parameters(E_eff, nu)),
                    Basis(mesh, ElementVector(ElementTetP1())))
    if verbose:
        print(f"[TechMesh] Assembly: {time.time()-t0:.1f}s")

    # 3. Boundary conditions
    z_coords = mesh.p[2]
    z_min, z_max = z_coords.min(), z_coords.max()
    height = z_max - z_min
    tol    = voxel_mm * 0.15

    bottom_node_ids = np.nonzero(z_coords < z_min + tol)[0]
    top_node_ids    = np.nonzero(z_coords > z_max - tol)[0]

    x_bc = np.zeros(basis.N)
    f    = np.zeros(basis.N)

    if load_type in ("compression", "tension"):
        sign   = -1.0 if load_type == "compression" else 1.0
        disp_z = sign * height * applied_strain
        # Component 2 is z. (This used to load the y component, which moved
        # the top face sideways.)
        x_bc[basis.node_dofs(top_node_ids, 2)] = disp_z

    elif load_type == "torque":
        x_c, y_c = mesh.p[0].mean(), mesh.p[1].mean()
        theta     = applied_strain
        for nid in top_node_ids:
            xi = mesh.p[0, nid] - x_c
            yi = mesh.p[1, nid] - y_c
            x_bc[nid*3 + 0] = xi*np.cos(theta) - yi*np.sin(theta) - xi
            x_bc[nid*3 + 1] = xi*np.sin(theta) + yi*np.cos(theta) - yi

    # 4. Solve
    if verbose:
        print("[TechMesh] Condensing and solving...")
    t0 = time.time()

    all_bc_dofs = np.concatenate([basis.node_dofs(bottom_node_ids),
                                  basis.node_dofs(top_node_ids)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        K_c, f_c, _, I = condense(K, f, x=x_bc, D=all_bc_dofs)

    if verbose:
        print(f"[TechMesh] Condensed: {K_c.shape[0]} DOFs")

    u_free     = solve_linear(K_c, f_c, near_null=rigid_body_modes(mesh.p, I))
    solve_time = time.time() - t0

    u      = x_bc.copy()
    u[I]   = u_free
    ux, uy, uz = u[0::3], u[1::3], u[2::3]

    if verbose:
        print(f"[TechMesh] Solved in {solve_time:.1f}s")

    # 5. Post-process
    apparent_modulus       = None
    apparent_shear_modulus = None
    voigt_bound            = E_bone * BV_TV

    if load_type in ("compression", "tension"):
        f_full   = K @ u
        reaction = abs(f_full[basis.node_dofs(bottom_node_ids, 2)].sum())
        area     = (mesh.p[0].max() - mesh.p[0].min()) * (mesh.p[1].max() - mesh.p[1].min())
        if area > 0 and applied_strain != 0:
            apparent_modulus = float(reaction / area / abs(applied_strain))
    elif load_type == "torque":
        # Reaction torque about the vertical axis through the centre of the
        # top face, turned into an apparent shear modulus with the torsion
        # constant of the bounding cross-section: G = T L / (J theta).
        f_full = K @ u
        xr = mesh.p[0, top_node_ids] - x_c
        yr = mesh.p[1, top_node_ids] - y_c
        torque = float(np.sum(xr * f_full[top_node_ids*3 + 1]
                              - yr * f_full[top_node_ids*3 + 0]))
        J = rect_torsion_constant(mesh.p[0].max() - mesh.p[0].min(),
                                  mesh.p[1].max() - mesh.p[1].min())
        if J > 0 and applied_strain != 0:
            apparent_shear_modulus = float(abs(torque) * height / (J * abs(applied_strain)))

    if verbose:
        print("[TechMesh] Extracting strains...")
    strain_field = extract_element_strains(mesh, u)

    total_time = time.time() - t_total
    if verbose:
        print(f"[TechMesh] Total: {total_time:.1f}s")
        if apparent_modulus is not None:
            print(f"[TechMesh] E_apparent={apparent_modulus:.0f} MPa, "
                  f"Voigt={voigt_bound:.0f} MPa, "
                  f"ratio={apparent_modulus/voigt_bound:.3f}")

    return {
        "displacement":           (ux, uy, uz),
        "strain_field":           strain_field,
        "apparent_modulus":       apparent_modulus,
        "apparent_shear_modulus": apparent_shear_modulus,
        "voigt_bound":            voigt_bound,
        "n_elements":             mesh.nelements,
        "n_nodes":                mesh.nvertices,
        "solve_time":             solve_time,
        "total_time":             total_time,
        "mesh":                   mesh,
        "load_type":              load_type,
        "applied_strain":         applied_strain,
        "BV_TV":                  BV_TV,
        "E_bone":                 E_bone,
        "E_elem":                 E_elem,
        "solver":                 "techmesh",
        "removed_voxels":         int(n_removed),
    }
