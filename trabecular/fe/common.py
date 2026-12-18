"""
trabecular.fe.common
====================
Pieces shared by the two micro-FE solvers (voxel/hexahedral and TechMesh/
tetrahedral), kept in one place so both behave the same way:

* ``solve_linear``         direct solve for small systems, preconditioned
                           conjugate gradients for large ones
* ``NodalDofs``            numbering of the unknowns without the memory cost
                           of a full scikit-fem basis
* ``assemble_elasticity``  stiffness assembly from one reference element per
                           element shape, with a Young's modulus per element
* ``equivalent_strain``    von Mises equivalent strain (standard definition)
* ``max_principal_strain`` largest eigenvalue of the strain tensor
* ``rect_torsion_constant`` Saint-Venant torsion constant of a rectangle

Strain convention used everywhere: eps_xy, eps_xz, eps_yz are TENSOR shear
components, eps_ij = (du_i/dx_j + du_j/dx_i) / 2. Engineering shear is twice
that.

Settings (environment variables):

    TRABECULAR_FE_SOLVER=direct   always use the direct solver
    TRABECULAR_FE_SOLVER=pcg      always use conjugate gradients
    (unset or "auto")             direct below DIRECT_MAX_DOFS, PCG above

    TRABECULAR_FE_PRECONDITIONER=jacobi   diagonal preconditioner
    TRABECULAR_FE_PRECONDITIONER=amg      algebraic multigrid (needs pyamg)
    (unset or "auto")             multigrid above AMG_MIN_DOFS when pyamg is
                                  installed, otherwise diagonal
"""
from __future__ import annotations

import os
import warnings

import numpy as np

# ── Linear solve ─────────────────────────────────────────────────────────────

# Below this many unknowns the direct solver takes a few seconds at most.
DIRECT_MAX_DOFS = 20_000
# Relative residual for conjugate gradients. 1e-6 gives the apparent modulus
# to 7 significant figures and element strains to about 1e-6 of their range,
# and was 1.4-1.9x faster than 1e-10 on a 96 x 96 x 40 volume (October
# 2026). Set TRABECULAR_FE_RTOL (e.g. 1e-10) for a tighter solve; it is read
# at every solve.
PCG_RTOL = 1e-6
# Above this many unknowns algebraic multigrid pays for its set-up time:
# on the 128 x 128 x 40 test volume at full resolution (about a million
# unknowns) it was about 1.7x faster than the diagonal preconditioner, at the
# cost of 1-2 GB more memory; at a sixth of that size it was slower.
AMG_MIN_DOFS = 400_000


def rigid_body_modes(points: np.ndarray, dofs: np.ndarray) -> np.ndarray:
    """The six rigid-body motions restricted to the given unknowns.

    points : (3, n_nodes) node coordinates
    dofs   : unknown numbers, stored node by node (3 * node + component)

    Returned as an (len(dofs), 6) array; multigrid uses them as the
    near-null space of linear elasticity.
    """
    dofs = np.asarray(dofs, dtype=np.int64)
    node, comp = dofs // 3, dofs % 3
    x, y, z = (np.asarray(points[i], dtype=float)[node] for i in range(3))
    B = np.zeros((dofs.size, 6))
    for c in range(3):
        B[comp == c, c] = 1.0
    # rotations about z, x and y
    B[comp == 0, 3], B[comp == 1, 3] = -y[comp == 0], x[comp == 1]
    B[comp == 1, 4], B[comp == 2, 4] = -z[comp == 1], y[comp == 2]
    B[comp == 2, 5], B[comp == 0, 5] = -x[comp == 2], z[comp == 0]
    return B


def _amg_preconditioner(K, near_null):
    import pyamg
    ml = pyamg.smoothed_aggregation_solver(K, B=near_null, max_coarse=500)
    return ml.aspreconditioner(cycle="V")

# Filled in by the last call, for logging and tests.
last_solve_info: dict = {}


def _direct(K, f):
    from skfem.utils import solve
    return solve(K, f)


def _cg(K, f, M, rtol, maxiter):
    """Returns (solution, flag, iterations)."""
    from scipy.sparse.linalg import cg
    count = [0]

    def _count(_xk):
        count[0] += 1

    try:
        u, flag = cg(K, f, rtol=rtol, atol=0.0, maxiter=maxiter, M=M, callback=_count)
    except TypeError:            # SciPy < 1.12 calls the tolerance "tol"
        count[0] = 0
        u, flag = cg(K, f, tol=rtol, atol=0.0, maxiter=maxiter, M=M, callback=_count)
    return u, flag, count[0]


def load_bearing_mask(mask: np.ndarray, axis: int = 0):
    """The bone that can carry load between the two loaded faces.

    Keeps the face-connected (6-connected) parts of the mask that touch both
    end faces along ``axis``. Pieces joined only by an edge or a corner, or
    that touch one face or none, carry no load in a voxel or Kuhn-tetrahedral
    mesh but add unknowns and can make the stiffness matrix singular. If no
    part spans the faces, the largest 26-connected component is returned (the
    previous behaviour). Returns (mask as uint8, number of voxels removed).
    """
    from scipy import ndimage as ndi
    m = np.asarray(mask).astype(bool)
    if not m.any():
        return m.astype(np.uint8), 0
    lab, n = ndi.label(m)
    first = np.take(lab, 0, axis=axis)
    last = np.take(lab, -1, axis=axis)
    span = np.intersect1d(np.unique(first[first > 0]), np.unique(last[last > 0]))
    if span.size:
        keep = np.isin(lab, span)
    else:
        lab26, _ = ndi.label(m, ndi.generate_binary_structure(3, 2))
        sizes = np.bincount(lab26.ravel())
        sizes[0] = 0
        keep = lab26 == sizes.argmax()
    return keep.astype(np.uint8), int(m.sum() - keep.sum())


def solve_linear(K, f, rtol: float | None = None, maxiter: int | None = None,
                 near_null: np.ndarray | None = None):
    """Solve K u = f for a symmetric positive definite stiffness matrix.

    A direct sparse factorisation is exact but its time and memory grow very
    quickly in 3-D, so above DIRECT_MAX_DOFS unknowns the system is solved
    with conjugate gradients, preconditioned by algebraic multigrid (large
    systems, when pyamg is installed and ``near_null`` - the rigid-body modes,
    see rigid_body_modes - is given) or by the diagonal. If that does not
    converge the direct solver is used instead.
    """
    import scipy.sparse as sp
    from scipy.sparse.linalg import LinearOperator

    mode = os.environ.get("TRABECULAR_FE_SOLVER", "auto").strip().lower()
    if rtol is None:
        try:
            rtol = float(os.environ.get("TRABECULAR_FE_RTOL", "") or PCG_RTOL)
        except ValueError:
            rtol = PCG_RTOL
    n = int(K.shape[0])
    last_solve_info.clear()
    last_solve_info.update(n_dofs=n, method="direct", iterations=0, residual=None)

    if mode == "direct" or (mode != "pcg" and n <= DIRECT_MAX_DOFS):
        return _direct(K, f)

    K = sp.csr_matrix(K)
    f = np.asarray(f, dtype=float).ravel()
    f_norm = float(np.linalg.norm(f))
    if f_norm == 0.0:
        return np.zeros(n)

    diag = K.diagonal().astype(float)
    if not np.all(np.isfinite(diag)) or np.any(diag <= 0.0):
        return _direct(K, f)          # not positive definite: leave it to the direct solver

    pre = os.environ.get("TRABECULAR_FE_PRECONDITIONER", "auto").strip().lower()
    want_amg = near_null is not None and (pre == "amg" or (pre == "auto" and n >= AMG_MIN_DOFS))
    M, method = None, "pcg"
    if want_amg:
        try:
            M = _amg_preconditioner(K, near_null)
            method = "pcg-amg"
        except ImportError:
            M = None                  # pyamg not installed: diagonal instead
        except Exception as exc:      # pragma: no cover - defensive
            warnings.warn(f"multigrid set-up failed ({exc}); using the diagonal")
            M = None
    if M is None:
        inv_diag = 1.0 / diag
        M = LinearOperator(K.shape, matvec=lambda x: inv_diag * x, dtype=float)
    u, flag, iterations = _cg(K, f, M, rtol, maxiter or max(5000, n // 20))

    residual = float(np.linalg.norm(K @ u - f) / f_norm)
    last_solve_info.update(method=method, residual=residual, flag=int(flag),
                           iterations=int(iterations))
    if flag != 0 or not np.isfinite(residual) or residual > 100.0 * rtol:
        warnings.warn(
            f"Conjugate-gradient FE solve did not converge (residual "
            f"{residual:.1e}); using the direct solver instead.")
        last_solve_info.update(method="direct (after PCG did not converge)")
        return _direct(K, f)
    return u


# ── Numbering of the unknowns ────────────────────────────────────────────────

class NodalDofs:
    """Numbering of the unknowns for a displacement field with one (x, y, z)
    triple per mesh node, as used by both solvers.

    scikit-fem's ``Basis`` provides the same numbering but also stores the
    shape functions of every element, which takes several GB on a large
    volume. The stiffness matrix here is built from reference elements, so
    only the numbering is needed:

        N             number of unknowns (3 per node)
        nodal_dofs    (3, n_nodes): unknown number of component c at node n
        element_dofs  (n_local, n_elements): unknowns of each element, in
                      scikit-fem's local order
    """

    def __init__(self, mesh, elem):
        from skfem import Basis

        self.mesh = mesh
        self.elem = elem
        nv = int(mesh.nvertices)
        self.N = 3 * nv
        self.nodal_dofs = np.arange(3 * nv, dtype=np.int64).reshape(nv, 3).T

        # Take the local ordering from scikit-fem itself, on a single element.
        n_corners = mesh.t.shape[0]
        one = type(mesh)(np.ascontiguousarray(mesh.p[:, mesh.t[:, 0]]),
                         np.arange(n_corners, dtype=np.int64)[:, None])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            b1 = Basis(one, elem, intorder=1)
        expected = np.arange(3 * n_corners).reshape(n_corners, 3).T
        if b1.N != 3 * n_corners or not np.array_equal(b1.nodal_dofs, expected):
            raise ValueError("unexpected numbering of unknowns in scikit-fem")
        local = b1.element_dofs[:, 0]
        self._local_node = local // 3
        self._local_comp = local % 3
        self.element_dofs = 3 * mesh.t[self._local_node, :] + self._local_comp[:, None]

    def node_dofs(self, nodes, component=None):
        """Unknown numbers at the given nodes (one component, or all three)."""
        nodes = np.asarray(nodes, dtype=np.int64)
        if component is None:
            return (3 * nodes[:, None] + np.arange(3)[None, :]).ravel()
        return 3 * nodes + int(component)


# ── Stiffness assembly ───────────────────────────────────────────────────────

def _reference_stiffness(mesh, basis, element_index: int, nu: float) -> np.ndarray:
    """Element stiffness matrix for E = 1, in the element's local DOF order.

    It is computed by scikit-fem itself on a one-element mesh, so it is the
    same matrix scikit-fem would assemble for that element.
    """
    from skfem import Basis
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    nodes = mesh.t[:, element_index]
    one = type(mesh)(np.ascontiguousarray(mesh.p[:, nodes]),
                     np.arange(len(nodes), dtype=np.int64)[:, None])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b1 = Basis(one, basis.elem)
        K1 = np.asarray(linear_elasticity(*lame_parameters(1.0, nu)).assemble(b1).todense())
    loc = b1.element_dofs[:, 0]
    return K1[np.ix_(loc, loc)]


def assemble_elasticity(mesh, basis, nu: float, E, n_shapes: int = 1,
                        chunk: int = 20_000):
    """Assemble the linear-elastic stiffness matrix for a voxel-based mesh.

    Every voxel is meshed the same way, so the mesh contains only a few
    distinct element shapes: one for hexahedra, six for the Kuhn tetrahedra
    (element ``e`` has shape ``e % n_shapes``). For a fixed Poisson ratio the
    element stiffness is proportional to Young's modulus, so the global matrix
    is the reference matrix of each shape, scaled by each element's modulus,
    added in at that element's degrees of freedom. This is the same matrix
    scikit-fem assembles, built much faster, and it allows a different
    modulus in every element.

    Parameters
    ----------
    E        : Young's modulus, a number or an array with one value per element
    n_shapes : number of distinct element shapes, in repeating order

    Returns
    -------
    scipy CSR matrix, or None if the elements are not in fact identical in
    shape (the caller should then fall back to scikit-fem's own assembly).
    """
    import scipy.sparse as sp

    ne = int(mesh.nelements)
    E_elem = np.broadcast_to(np.asarray(E, dtype=float), (ne,))
    edofs = basis.element_dofs                       # (n_local, ne)
    n_local = edofs.shape[0]
    N = int(basis.N)
    h = float(np.abs(mesh.p[:, mesh.t[1, 0]] - mesh.p[:, mesh.t[0, 0]]).max())
    K = sp.csr_matrix((N, N))
    index_type = np.int32 if N < 2**31 - 1 else np.int64

    for shape in range(n_shapes):
        idx = np.arange(shape, ne, n_shapes)
        if idx.size == 0:
            continue
        # Safety check: every element of this shape must be a translated copy
        # of the reference element, corner for corner.
        corners = mesh.p[:, mesh.t[:, idx]]          # (3, n_corners, n_in_group)
        edges = corners - corners[:, :1, :]
        if not np.allclose(edges, edges[:, :, :1], atol=1e-9 * h, rtol=0.0):
            return None

        Ke = _reference_stiffness(mesh, basis, int(idx[0]), nu).ravel()
        for start in range(0, idx.size, chunk):
            sel = idx[start:start + chunk]
            d = edofs[:, sel]                         # (n_local, n_sel)
            rows = np.repeat(d, n_local, axis=0).ravel().astype(index_type, copy=False)
            cols = np.tile(d, (n_local, 1)).ravel().astype(index_type, copy=False)
            data = (Ke[:, None] * E_elem[sel][None, :]).ravel()
            K = K + sp.coo_matrix((data, (rows, cols)), shape=(N, N)).tocsr()
    return K


# ── Strain measures ──────────────────────────────────────────────────────────

def equivalent_strain(eps_xx, eps_yy, eps_zz, eps_xy, eps_xz, eps_yz):
    """Von Mises equivalent strain from tensor strain components.

        eps_eq = sqrt(2/3 * e:e),  e = deviatoric strain tensor

    which equals the axial strain for an incompressible bar in uniaxial
    stress, and gamma / sqrt(3) in pure shear (gamma = engineering shear).
    """
    return (np.sqrt(2.0) / 3.0) * np.sqrt(
        (eps_xx - eps_yy) ** 2 + (eps_yy - eps_zz) ** 2 + (eps_zz - eps_xx) ** 2
        + 6.0 * (eps_xy ** 2 + eps_xz ** 2 + eps_yz ** 2)
    )


def max_principal_strain(eps_xx, eps_yy, eps_zz, eps_xy, eps_xz, eps_yz,
                         chunk: int = 200_000):
    """Largest principal strain of every element (tensor shear components)."""
    n = len(eps_xx)
    out = np.empty(n)
    for s in range(0, n, chunk):
        e = slice(s, s + chunk)
        T = np.empty((len(eps_xx[e]), 3, 3))
        T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = eps_xx[e], eps_yy[e], eps_zz[e]
        T[:, 0, 1] = T[:, 1, 0] = eps_xy[e]
        T[:, 0, 2] = T[:, 2, 0] = eps_xz[e]
        T[:, 1, 2] = T[:, 2, 1] = eps_yz[e]
        out[e] = np.linalg.eigvalsh(T)[:, -1]
    return out


# ── Torsion ──────────────────────────────────────────────────────────────────

def rect_torsion_constant(width_a: float, width_b: float) -> float:
    """Saint-Venant torsion constant J of a solid a x b rectangle.

    J = a b^3 (1/3 - 0.21 (b/a) (1 - b^4 / (12 a^4))),  a >= b
    (0.1406 a^4 for a square). Used to turn a reaction torque into an
    apparent shear modulus G = T L / (J theta) for the specimen's bounding
    cross-section.
    """
    a, b = max(width_a, width_b), min(width_a, width_b)
    if a <= 0 or b <= 0:
        return 0.0
    return a * b ** 3 * (1.0 / 3.0 - 0.21 * (b / a) * (1.0 - b ** 4 / (12.0 * a ** 4)))


# ── Element results on the voxel grid ────────────────────────────────────────

def element_voxel_index(centroids, voxel_mm: float):
    """Voxel (i, j, k) containing each element centroid.

    An element of voxel i has its centroid strictly inside [i, i+1) voxel
    widths, so the index is the floor of the position. (Rounding instead,
    as the pages used to, sends the centroid at i + 0.5 to the nearest even
    number, which leaves gaps and shifts values by a voxel.)
    """
    idx = np.floor(np.asarray(centroids, dtype=float) / float(voxel_mm) + 1e-9).astype(np.int64)
    return idx[:, 0], idx[:, 1], idx[:, 2]


def strain_to_voxels(strain_field: dict, shape_zyx, voxel_mm: float,
                     component: str = "eps_von_mises", fill: float = 0.0) -> np.ndarray:
    """Put an element strain component on the (Z, Y, X) voxel grid.

    Each voxel gets the mean over the elements inside it (one hexahedron, or
    six tetrahedra). Voxels with no element get ``fill``.
    """
    nz, ny, nx = (int(n) for n in shape_zyx)
    values = np.asarray(strain_field[component], dtype=float)
    i, j, k = element_voxel_index(strain_field["centroids"], voxel_mm)
    ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny) & (k >= 0) & (k < nz)
    flat = (k[ok] * ny + j[ok]) * nx + i[ok]
    total = np.bincount(flat, weights=values[ok], minlength=nz * ny * nx)
    count = np.bincount(flat, minlength=nz * ny * nx)
    out = np.full(nz * ny * nx, float(fill))
    hit = count > 0
    out[hit] = total[hit] / count[hit]
    return out.reshape(nz, ny, nx)


def strain_to_slice(values, centroids, nx: int, ny: int, voxel_mm: float,
                    z_mm: float) -> np.ndarray:
    """Element values in the voxel layer containing height ``z_mm``.

    Returns an (nx, ny) array (x first), NaN where the layer has no element.
    """
    values = np.asarray(values, dtype=float)
    i, j, k = element_voxel_index(centroids, voxel_mm)
    layer = int(np.floor(float(z_mm) / float(voxel_mm) + 1e-9))
    ok = (k == layer) & (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    flat = i[ok] * ny + j[ok]
    total = np.bincount(flat, weights=values[ok], minlength=nx * ny)
    count = np.bincount(flat, minlength=nx * ny)
    out = np.full(nx * ny, np.nan)
    hit = count > 0
    out[hit] = total[hit] / count[hit]
    return out.reshape(nx, ny)


def strain_on_grid(field, shape):
    """``field`` on the voxel grid ``shape``, or None if it does not fit.

    The FE page solves on every 2nd or 4th voxel when the bone is large, so
    its strain map can be 2 or 4 times coarser than the scan. Each coarse
    voxel is repeated to cover the voxels it stands for.
    """
    field = np.asarray(field)
    if field.shape == tuple(shape):
        return field
    f = {round(n / s) for n, s in zip(shape, field.shape) if s}
    if len(f) != 1 or (f := f.pop()) not in (2, 4):
        return None
    if any(abs(s * f - n) >= f for n, s in zip(shape, field.shape)):
        return None
    up = field.repeat(f, 0).repeat(f, 1).repeat(f, 2)
    pad = [(0, max(0, n - s)) for n, s in zip(shape, up.shape)]
    return np.pad(up, pad, mode="edge")[:shape[0], :shape[1], :shape[2]]


def fill_from_bone(field):
    """Give voxels with no value (0, outside the bone) the value of the nearest bone voxel.

    The surface lies half-way between bone and marrow voxels, so without this
    every value read on the surface is mixed with the zeros of the marrow and
    thin trabeculae look unstrained.
    """
    from scipy.ndimage import distance_transform_edt
    field = np.asarray(field, dtype=np.float32)
    empty = ~np.isfinite(field) | (field == 0)
    if not empty.any() or empty.all():
        return np.nan_to_num(field)
    idx = distance_transform_edt(empty, return_distances=False, return_indices=True)
    return field[tuple(idx)]
