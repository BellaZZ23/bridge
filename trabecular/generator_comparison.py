"""
trabecular.generator_comparison
===============================
Benchmark of the synthetic bone generator against other published ways of
making trabecular-like structures, scored against real micro-CT.

Protocol ("matched on two, judged on the rest")
-----------------------------------------------
Every generator is given the same two targets taken from each real cube:
BV/TV (hit exactly by the threshold) and mean Tb.Th (hit by choosing the
generator's one length-scale parameter from a calibration table). Everything
else - spacing, number, surface density, connectivity, plate/rod character,
anisotropy, two-point correlation and FE apparent stiffness - is not tuned,
so it shows how bone-like each method's architecture is.

As a yardstick, each real cube is also paired with the most similar real
cube (BV/TV and Tb.Th) from a different specimen. A generator that is as
close to a real cube as another real cube is, is at the "real-to-real" floor.

Comparators (isotropic, re-implemented here from their papers)
----------------------------------------------------------------------
ours            v15 zero-crossing Gaussian random field (this project),
                default settings (close_iters=3)
ours_c1         the same with close_iters=1, which lowers its Tb.Th floor
ours_aniso      close_iters=1 and the field stretched 2x along Z (axis 0)
ours_perf       ours_aniso with perforated walls (perforation 0.3 at twice the
                field scale) and surface smoothing 0.8 (October 2026)
ours_perf15     the same with perforation 0.15
ours_perf15_img ours_perf15 passed through simulated micro-CT, Gaussian
                smoothing (1 voxel) and re-segmentation at the BV/TV of the mask,
                as the real cubes were imaged; calibrated on the imaged Tb.Th
blobs           level cut of smoothed white noise (PoreSpy ``blobs``)
spinodoid       level cut of a narrow-band Gaussian random field
                (Kumar et al. 2020, npj Comput Mater 6:73)
gyroid          solid-network gyroid TPMS, random orientation and phase
voronoi_rods    struts along the edges of a Poisson-Voronoi tessellation
                (the open-cell / dual-lattice family, Vafaeefar et al.)
voronoi_plates  walls along the faces of a Poisson-Voronoi tessellation
                (the closed-cell foam family)

Main functions
--------------
generate(method, shape, bvtv, scale, seed)   one structure
build_calibration(method, ...)                Tb.Th against scale table
scale_for(table, bvtv, tbth_um)               invert the table
measure(mask, voxel_um)                       every metric used
apparent_modulus(mask, voxel_um, axis)        voxel micro-FE
compare(real_rows, method_rows)               the summary statistics
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

METHODS = ("ours", "ours_c1", "ours_aniso", "ours_perf", "ours_perf15", "ours_perf15_img", "blobs", "spinodoid", "gyroid", "voronoi_rods", "voronoi_plates")
LABELS = {
    "ours": "This work (v15 zero-crossing GRF)",
    "ours_c1": "This work, close_iters=1",
    "ours_aniso": "This work, close_iters=1, aniso_ratio=2",
    "ours_perf": "This work, anisotropic, perforated",
    "ours_perf15": "This work, anisotropic, perforated 0.15",
    "ours_perf15_img": "This work, perforated 0.15, through imaging",
    "blobs": "Blobs (level-cut GRF)",
    "spinodoid": "Spinodoid",
    "gyroid": "Gyroid TPMS",
    "voronoi_rods": "Voronoi rods (open cell)",
    "voronoi_plates": "Voronoi plates (closed cell)",
    "real_other": "Real, other specimen (floor)",
}
# Range of each method's length-scale parameter, in voxels.
SCALE_RANGE = {
    "ours": (0.8, 6.0),           # base_sigma of the Gaussian field
    "ours_c1": (0.8, 6.0),
    "ours_aniso": (0.8, 6.0),
    "ours_perf": (0.6, 5.0),
    "ours_perf15": (0.6, 5.0),
    "ours_perf15_img": (0.5, 5.0),
    "blobs": (1.0, 8.0),          # smoothing sigma
    "spinodoid": (6.0, 48.0),     # wavelength
    "gyroid": (6.0, 48.0),        # unit-cell period
    "voronoi_rods": (5.0, 40.0),  # mean seed spacing
    "voronoi_plates": (5.0, 40.0),
}
# Metrics that are calibrated and so not used to judge the methods.
CALIBRATED = ("BVTV", "TbTh_um")
JUDGED = ("TbSp_um", "TbN_per_mm", "BSBV_per_mm", "ConnD_per_mm3", "DA",
          "corr_len_xy_um", "corr_len_z_um", "E_z_rel", "E_x_rel")
# Reported for comparison with earlier studies but not scored: SMI does not
# separate plates from rods when most of the surface is concave, as in
# trabecular bone (Salmon et al., 2015), and BoneJ2 no longer provides it.
REPORTED = ("SMI",)
# The judged metrics that do not depend on direction. All the generators
# compared here are isotropic, so this subset shows how close each comes on
# architecture alone, setting the (shared) lack of anisotropy aside.
ISOTROPIC = ("TbSp_um", "TbN_per_mm", "BSBV_per_mm", "ConnD_per_mm3",
             "corr_len_xy_um", "E_mean_rel")
# How strongly the structure is oriented along the axial direction.
ANISOTROPY = ("DA", "corr_ratio", "E_ratio")
METRIC_LABELS = {
    "BVTV": "BV/TV", "TbTh_um": "Tb.Th (µm)", "TbSp_um": "Tb.Sp (µm)",
    "TbN_per_mm": "Tb.N (1/mm)", "BSBV_per_mm": "BS/BV (1/mm)",
    "ConnD_per_mm3": "Conn.D (1/mm³)", "SMI": "SMI", "DA": "DA",
    "corr_len_xy_um": "Corr. length, in-plane (µm)",
    "corr_len_z_um": "Corr. length, axial (µm)",
    "E_z_rel": "E axial / E tissue", "E_x_rel": "E transverse / E tissue",
    "E_mean_rel": "E mean / E tissue", "E_ratio": "E axial / E transverse",
    "corr_ratio": "Corr. length axial / in-plane",
}
MIN_ISLAND = 50   # voxels; same clean-up as the real cubes


# ── Generators ───────────────────────────────────────────────────────────────

def _level_cut(field: np.ndarray, bvtv: float) -> np.ndarray:
    """Bone = the top ``bvtv`` fraction of the field."""
    return field >= np.quantile(field, 1.0 - float(bvtv))


def _remove_islands(mask: np.ndarray, min_size: int = MIN_ISLAND) -> np.ndarray:
    lab, n = ndi.label(mask, structure=ndi.generate_binary_structure(3, 3))
    if n <= 1:
        return mask
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return np.isin(lab, np.flatnonzero(sizes >= min_size))


def _blobs_field(shape, scale, rng):
    return ndi.gaussian_filter(rng.standard_normal(shape), float(scale), mode="wrap")


def _spinodoid_field(shape, scale, rng, bandwidth=0.1):
    """Gaussian random field with all its energy near one wavelength."""
    noise = rng.standard_normal(shape)
    k = np.meshgrid(*[np.fft.fftfreq(n) for n in shape[:-1]],
                    np.fft.rfftfreq(shape[-1]), indexing="ij")
    kmag = np.sqrt(sum(ki ** 2 for ki in k))
    k0 = 1.0 / float(scale)
    shell = np.exp(-0.5 * ((kmag - k0) / (bandwidth * k0)) ** 2)
    return np.fft.irfftn(np.fft.rfftn(noise) * shell, s=shape)


def _random_rotation(rng):
    q = rng.standard_normal(4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([
        [a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
        [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
        [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d]])


def _gyroid_field(shape, scale, rng):
    grids = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in shape], indexing="ij")
    pts = np.stack([g.ravel() for g in grids])
    R = _random_rotation(rng)
    x, y, z = (R @ pts) * (2 * np.pi / float(scale)) + rng.uniform(0, 2 * np.pi, (3, 1))
    f = np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)
    return f.reshape(shape)


def _voronoi_field(shape, scale, rng, kind):
    """Distance-based field that peaks on Voronoi edges (rods) or faces (plates)."""
    from scipy.spatial import cKDTree
    pad = 2.0 * float(scale)
    lo = -pad
    hi = np.array(shape, dtype=float) + pad
    n_seeds = max(8, int(round(np.prod(hi - lo) / float(scale) ** 3)))
    seeds = rng.uniform(lo, hi, size=(n_seeds, 3))
    grids = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in shape], indexing="ij")
    pts = np.stack([g.ravel() for g in grids], axis=1)
    d, _ = cKDTree(seeds).query(pts, k=3)
    if kind == "rods":      # three cells meet on an edge
        f = -(d[:, 2] - d[:, 0])
    else:                   # two cells meet on a face
        f = -(d[:, 1] - d[:, 0])
    return f.reshape(shape)


def _ours(shape, bvtv, scale, seed, close_iters=3, aniso_ratio=1.0, perforation=0.0,
          smoothing=0.35):
    from trabecular.fe.coupling import generate_bone_volume
    nz, ny, nx = shape
    out = generate_bone_volume(nx=nx, ny=ny, nz=nz, target_bvtv=float(bvtv),
                               base_sigma=float(scale), seed=int(seed),
                               close_iters=int(close_iters),
                               aniso_ratio=float(aniso_ratio),
                               perforation=float(perforation), smoothing=float(smoothing),
                               verbose=False, measure=False)
    return np.asarray(out["bone_mask"]).astype(bool)


def generate(method: str, shape, bvtv: float, scale: float, seed: int = 0) -> np.ndarray:
    """One binary structure, (Z, Y, X), boolean."""
    shape = tuple(int(s) for s in shape)
    if method == "ours":
        return _ours(shape, bvtv, scale, seed)
    if method == "ours_c1":
        return _ours(shape, bvtv, scale, seed, close_iters=1)
    if method == "ours_aniso":
        return _ours(shape, bvtv, scale, seed, close_iters=1, aniso_ratio=2.0)
    if method == "ours_perf":
        return _ours(shape, bvtv, scale, seed, close_iters=1, aniso_ratio=2.0,
                     perforation=0.3, smoothing=0.8)
    if method == "ours_perf15":
        return _ours(shape, bvtv, scale, seed, close_iters=1, aniso_ratio=2.0,
                     perforation=0.15, smoothing=0.8)
    if method == "ours_perf15_img":
        m = _ours(shape, bvtv, scale, seed, close_iters=1, aniso_ratio=2.0,
                  perforation=0.15, smoothing=0.8)
        return imaged(m, seed)
    rng = np.random.default_rng(int(seed))
    if method == "blobs":
        f = _blobs_field(shape, scale, rng)
    elif method == "spinodoid":
        f = _spinodoid_field(shape, scale, rng)
    elif method == "gyroid":
        f = _gyroid_field(shape, scale, rng)
    elif method == "voronoi_rods":
        f = _voronoi_field(shape, scale, rng, "rods")
    elif method == "voronoi_plates":
        f = _voronoi_field(shape, scale, rng, "plates")
    else:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    return _remove_islands(_level_cut(f, bvtv))


def imaged(mask, seed: int = 0, sigma: float = 1.0) -> np.ndarray:
    """A binary structure as it would be segmented from a micro-CT scan:
    simulated greyscale, Gaussian smoothing (sigma, voxels) and a threshold
    that keeps the volume fraction of the mask."""
    from trabecular.fe.coupling import generate_grayscale
    m = np.asarray(mask).astype(np.uint8)
    if not m.any():
        return m.astype(bool)
    g = ndi.gaussian_filter(np.asarray(generate_grayscale(m, seed=int(seed)), np.float32), sigma)
    return g > np.quantile(g, 1.0 - float(m.mean()))


# ── Calibration of the length scale to Tb.Th ────────────────────────────────

def mean_thickness_um(mask: np.ndarray, voxel_um: float) -> float:
    from trabecular.fe.measurements import local_thickness_map
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return 0.0
    return float(local_thickness_map(mask)[mask].mean() * voxel_um)


def build_calibration(method: str, shape, voxel_um: float,
                      bvtv_grid=(0.30, 0.38, 0.46), n_scales: int = 8,
                      seeds=(1001, 1002)) -> dict:
    """Tb.Th (µm) for a grid of BV/TV and length scales (geometric spacing)."""
    lo, hi = SCALE_RANGE[method]
    scales = np.geomspace(lo, hi, n_scales)
    table = np.zeros((len(bvtv_grid), n_scales))
    for i, bv in enumerate(bvtv_grid):
        for j, s in enumerate(scales):
            table[i, j] = np.mean([mean_thickness_um(generate(method, shape, bv, s, sd), voxel_um)
                                   for sd in seeds])
    return {"method": method, "bvtv": np.asarray(bvtv_grid, float),
            "scales": scales, "tbth_um": table}


def scale_for(cal: dict, bvtv: float, tbth_um: float) -> float:
    """Length scale expected to give ``tbth_um`` at ``bvtv`` (clipped to range).

    Tb.Th is interpolated linearly in BV/TV between the table rows, then the
    scale is read off by monotone interpolation in log(scale).
    """
    bv, sc, tab = cal["bvtv"], cal["scales"], cal["tbth_um"]
    row = np.array([np.interp(bvtv, bv, tab[:, j]) for j in range(len(sc))])
    # make it monotone (thickness grows with scale) before inverting
    row = np.maximum.accumulate(row)
    if tbth_um <= row[0]:
        return float(sc[0])
    if tbth_um >= row[-1]:
        return float(sc[-1])
    keep = np.r_[True, np.diff(row) > 0]
    return float(np.exp(np.interp(tbth_um, row[keep], np.log(sc[keep]))))


# ── Metrics ──────────────────────────────────────────────────────────────────

def _surface_area(mask: np.ndarray, voxel_um: float) -> float:
    from skimage.measure import marching_cubes, mesh_surface_area
    if not mask.any() or mask.all():
        return 0.0
    v, f, _, _ = marching_cubes(np.pad(mask, 1).astype(np.float32), 0.5,
                                spacing=(voxel_um,) * 3)
    return float(mesh_surface_area(v, f))


def _fibonacci_directions(n: int) -> np.ndarray:
    """n unit vectors spread over a hemisphere (z, y, x order)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - i / n)            # 0..pi/2
    theta = np.pi * (1 + 5 ** 0.5) * i
    return np.column_stack([np.cos(phi), np.sin(phi) * np.sin(theta),
                            np.sin(phi) * np.cos(theta)])


def mil_fabric(mask: np.ndarray, n_dirs: int = 64, step: float = 1.0):
    """Mean intercept length fabric (Harrigan & Mann 1984), vectorised.

    For each direction the number of bone/marrow boundaries crossed per unit
    length is counted on every voxel at once by comparing the mask with a
    copy shifted ``step`` voxels along that direction. Returns
    (DA, axis of greatest MIL (z, y, x), eigenvalues), with
    DA = 1 - shortest / longest radius of the fitted ellipsoid. This was the
    DA reported before November 2026; it reads about 24% lower than BoneJ on
    real bone. ``measure()`` now reports BoneJ's definition from
    :func:`mil_anisotropy` as "DA" and keeps this value as "DA_fabric".
    """
    m = np.asarray(mask, dtype=np.float32)
    dirs = _fibonacci_directions(n_dirs)
    n = np.array(m.shape)
    core = tuple(slice(int(np.ceil(step)), int(s - np.ceil(step))) for s in n)
    grid = np.stack(np.meshgrid(*[np.arange(s.start, s.stop, dtype=np.float32) for s in core],
                                indexing="ij"))
    base = m[core]
    mil = np.empty(n_dirs)
    for k, d in enumerate(dirs):
        shifted = ndi.map_coordinates(m, grid + (step * d)[:, None, None, None],
                                      order=1, mode="nearest") >= 0.5
        crossings = np.count_nonzero(shifted != (base >= 0.5))
        mil[k] = base.size * step / max(crossings, 1)
    # fit 1/MIL^2 = d^T M d (BoneJ's quadric fit)
    A = np.column_stack([dirs[:, 0] ** 2, dirs[:, 1] ** 2, dirs[:, 2] ** 2,
                         2 * dirs[:, 0] * dirs[:, 1], 2 * dirs[:, 0] * dirs[:, 2],
                         2 * dirs[:, 1] * dirs[:, 2]])
    c, *_ = np.linalg.lstsq(A, 1.0 / mil ** 2, rcond=None)
    M = np.array([[c[0], c[3], c[4]], [c[3], c[1], c[5]], [c[4], c[5], c[2]]])
    w, v = np.linalg.eigh(M)
    w = np.clip(w, 1e-12, None)
    radii = 1.0 / np.sqrt(w)
    da = float(1.0 - radii.min() / radii.max())
    return da, v[:, int(np.argmin(w))], w


def mil_anisotropy(mask: np.ndarray, n_dirs: int = 300, n_lines: int | None = None,
                   increment: float = 1.73, seed: int = 0):
    """Degree of anisotropy by mean intercept length, as BoneJ computes it.

    Follows BoneJ's Anisotropy plugin (Doube 2015): for each of ``n_dirs``
    random directions, ``n_lines`` parallel lines with random offsets are
    cast through the volume and sampled every ``increment`` voxels
    (nearest voxel); MIL is the sampled length over the number of
    background-to-bone transitions. An ellipsoid is fitted to the points
    +/- MIL * direction, and DA = 1 - (shortest / longest radius)^2,
    i.e. 1 - smallest / largest eigenvalue of the fabric tensor (0 for
    isotropic, 1 for fully aligned). Returns (DA, axis of greatest MIL as
    a (z, y, x) unit vector, ellipsoid radii). The seed is fixed so that
    repeated calls give the same value. By default 3,000 lines per direction
    are cast through a 96-voxel cube, scaled with the cross-section for other
    sizes (at least 200), so that small cubes stay fast.
    """
    m = np.asarray(mask, dtype=bool)
    n = np.array(m.shape, dtype=float)
    if n_lines is None:
        n_lines = int(np.clip(3000 * (n.max() / 96.0) ** 2, 200, 3000))
    hi = (n - 1).astype(int)
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(n_dirs, 3))
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    c = (n - 1) / 2.0
    R = float(np.linalg.norm(n) / 2.0)
    t = np.arange(-R, R, increment)
    mil = np.empty(n_dirs)
    for k, d in enumerate(dirs):
        a = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(d, a)
        u /= np.linalg.norm(u)
        w = np.cross(d, u)
        off = rng.uniform(-R, R, (n_lines, 2))
        pts = c + off[:, None, 0:1] * u + off[:, None, 1:2] * w + t[None, :, None] * d
        inside = np.all((pts >= -0.5) & (pts <= n - 0.5), axis=2)
        idx = np.clip(np.floor(pts + 0.5).astype(int), 0, hi)
        v = m[idx[..., 0], idx[..., 1], idx[..., 2]]
        valid = inside[:, 1:] & inside[:, :-1]
        hits = np.count_nonzero(valid & ~v[:, :-1] & v[:, 1:])
        mil[k] = valid.sum() * increment / max(hits, 1)
    P = np.vstack([dirs * mil[:, None], -dirs * mil[:, None]])
    A = np.column_stack([P[:, 0] ** 2, P[:, 1] ** 2, P[:, 2] ** 2,
                         2 * P[:, 0] * P[:, 1], 2 * P[:, 0] * P[:, 2], 2 * P[:, 1] * P[:, 2]])
    q, *_ = np.linalg.lstsq(A, np.ones(len(P)), rcond=None)
    M = np.array([[q[0], q[3], q[4]], [q[3], q[1], q[5]], [q[4], q[5], q[2]]])
    lam, vec = np.linalg.eigh(M)
    lam = np.clip(lam, 1e-12, None)
    radii = 1.0 / np.sqrt(lam)
    da = float(1.0 - (radii.min() / radii.max()) ** 2)
    return da, vec[:, int(np.argmin(lam))], radii


def correlation_function(mask: np.ndarray, r_max: int = 40):
    """Normalised two-point correlation xi(r) = (S2 - phi^2) / (phi - phi^2).

    Returned along the axial direction (array axis 0) and in-plane (mean of
    axes 1 and 2), for r = 0..r_max voxels (at most half the shortest edge),
    without periodic wrap-around.
    """
    m = np.asarray(mask, dtype=np.float64)
    r_max = int(min(r_max, min(m.shape) // 2))
    phi = m.mean()
    if phi <= 0 or phi >= 1:
        z = np.zeros(r_max + 1)
        return z, z
    out = []
    for axis in range(3):
        a = np.moveaxis(m, axis, 0)
        n = a.shape[0]
        S2 = np.array([np.mean(a[: n - r] * a[r:]) for r in range(r_max + 1)])
        out.append((S2 - phi ** 2) / (phi - phi ** 2))
    return out[0], 0.5 * (out[1] + out[2])


def correlation_length(xi: np.ndarray, voxel_um: float) -> float:
    """Distance at which xi first falls to 1/e (µm, linear interpolation)."""
    below = np.flatnonzero(xi < np.exp(-1))
    if below.size == 0:
        return float(len(xi) - 1) * voxel_um
    r = int(below[0])
    x0, x1 = xi[r - 1], xi[r]
    frac = (x0 - np.exp(-1)) / (x0 - x1) if x0 != x1 else 0.0
    return float((r - 1 + frac) * voxel_um)


# ── Voxel micro-FE (apparent modulus) ────────────────────────────────────────

def _hex8_stiffness(nu: float) -> np.ndarray:
    """24 x 24 stiffness of a unit cube with E = 1 (trilinear, 2x2x2 Gauss).

    Local node a has corner offsets (dx, dy, dz) = bits of a (x fastest);
    unknowns are ordered (ux, uy, uz) per node.
    """
    lam = nu / ((1 + nu) * (1 - 2 * nu))
    mu = 1.0 / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2 * mu
    D[3:, 3:] = np.eye(3) * mu
    corners = np.array([[(a >> 0) & 1, (a >> 1) & 1, (a >> 2) & 1] for a in range(8)], float)
    sgn = 2 * corners - 1
    g = 1 / np.sqrt(3)
    K = np.zeros((24, 24))
    for gx in (-g, g):
        for gy in (-g, g):
            for gz in (-g, g):
                xi = np.array([gx, gy, gz])
                # dN/dxi for N_a = prod (1 + s_i xi_i) / 8; J = I/2 for a unit cube
                dN = np.empty((8, 3))
                for a in range(8):
                    f = 1 + sgn[a] * xi
                    dN[a] = sgn[a] * np.array([f[1] * f[2], f[0] * f[2], f[0] * f[1]]) / 8
                dN *= 2.0                           # d/dx = 2 d/dxi
                B = np.zeros((6, 24))
                for a in range(8):
                    bx, by, bz = dN[a]
                    B[:, 3 * a:3 * a + 3] = [[bx, 0, 0], [0, by, 0], [0, 0, bz],
                                             [by, bx, 0], [bz, 0, bx], [0, bz, by]]
                K += B.T @ D @ B * 0.125           # det J = 1/8, weights 1
    return K


def apparent_modulus(mask: np.ndarray, axis: int = 0, nu: float = 0.3,
                     strain: float = 0.01, rtol: float = 1e-7) -> float:
    """Apparent modulus along an array axis, relative to the tissue modulus.

    Uniaxial compression between fully bonded platens: the face at index 0
    along ``axis`` is fixed, the opposite face is moved by ``strain`` times
    the length along that axis with its other displacements held at zero.
    Only bone 6-connected to both platens carries load. Returns
    reaction / (face area x strain) / E_tissue (dimensionless; multiply by
    the tissue modulus for MPa). Independent of voxel size.
    """
    import scipy.sparse as sp
    from scipy.ndimage import label
    from trabecular.fe.common import rigid_body_modes, solve_linear

    m = np.moveaxis(np.asarray(mask, dtype=bool), axis, 0)   # load along array axis 0
    lab, n = label(m)                                          # 6-connected
    if n == 0:
        return 0.0
    both = np.intersect1d(np.unique(lab[0][lab[0] > 0]), np.unique(lab[-1][lab[-1] > 0]))
    if both.size == 0:
        return 0.0
    m = np.isin(lab, both)
    nz, ny, nx = m.shape
    ez, ey, ex = np.nonzero(m)
    # node (k, j, i) -> id; local node a = (dx, dy, dz) bits, x fastest
    offs = np.array([[(a >> 2) & 1, (a >> 1) & 1, (a >> 0) & 1] for a in range(8)])
    nk, nj, ni = ez[:, None] + offs[:, 0], ey[:, None] + offs[:, 1], ex[:, None] + offs[:, 2]
    gid = (nk * (ny + 1) + nj) * (nx + 1) + ni                # (ne, 8)
    used, conn = np.unique(gid, return_inverse=True)
    conn = conn.reshape(gid.shape)
    n_nodes = used.size
    # array axes (z, y, x) map to the element's (x, y, z) unknowns as follows:
    # local unknown c in (0, 1, 2) = displacement along array axis (2, 1, 0)
    Ke = _hex8_stiffness(nu)
    dofs = (3 * conn[:, :, None] + np.arange(3)).reshape(len(conn), 24)
    rows = np.repeat(dofs, 24, axis=1).ravel()
    cols = np.tile(dofs, (1, 24)).ravel()
    vals = np.tile(Ke.ravel(), len(conn))
    K = sp.coo_matrix((vals, (rows, cols)), shape=(3 * n_nodes, 3 * n_nodes)).tocsr()
    del rows, cols, vals
    k_of = used // ((ny + 1) * (nx + 1))
    bottom, top = np.flatnonzero(k_of == 0), np.flatnonzero(k_of == nz)
    u = np.zeros(3 * n_nodes)
    fixed = np.zeros(3 * n_nodes, dtype=bool)
    for nodes in (bottom, top):
        for c in range(3):
            fixed[3 * nodes + c] = True
    load_dofs = 3 * top + 2            # unknown 2 = displacement along array axis 0
    u[load_dofs] = -strain * nz
    free = np.flatnonzero(~fixed)
    Kff = K[free][:, free]
    rhs = -K[free][:, fixed] @ u[fixed]
    j_of = (used // (nx + 1)) % (ny + 1)
    i_of = used % (nx + 1)
    pts = np.vstack([i_of, j_of, k_of]).astype(float)
    u[free] = solve_linear(Kff, rhs, rtol=rtol, near_null=rigid_body_modes(pts, free))
    reaction = -(K[load_dofs] @ u).sum()
    return float(reaction / (ny * nx * strain))


def _bin2(mask: np.ndarray) -> np.ndarray:
    nz, ny, nx = (s // 2 for s in mask.shape)
    m = mask[:2 * nz, :2 * ny, :2 * nx].reshape(nz, 2, ny, 2, nx, 2).mean(axis=(1, 3, 5))
    return m >= 0.5


def measure(mask: np.ndarray, voxel_um: float, fe: bool = True, fe_bin: int = 2,
            r_max: int = 40) -> dict:
    """Every metric used in the comparison, for one cube.

    BV/TV, Tb.Th and Tb.Sp (sphere-fitting local thickness, means), Tb.N
    (BV/TV / Tb.Th, as elsewhere in this project), BS/BV (marching cubes),
    Conn.D ((1 - delta chi) / TV, 26-connected bone, edge-corrected as in BoneJ), SMI (BoneJ-style, from the
    surface change on one-voxel dilation), DA (MIL), correlation lengths and
    curves, and - if ``fe`` - apparent moduli along the axial (array axis 0)
    and one transverse (axis 2) direction, on the mask binned by ``fe_bin``.
    """
    from skimage.measure import euler_number
    from trabecular.fe.measurements import local_thickness_map, measure_smi
    m = np.asarray(mask, dtype=bool)
    tv_mm3 = m.size * (voxel_um / 1000.0) ** 3
    bvtv = float(m.mean())
    tb = local_thickness_map(m)[m].mean() * voxel_um if m.any() else 0.0
    sp_ = local_thickness_map(~m)[~m].mean() * voxel_um if (~m).any() else 0.0
    bs = _surface_area(m, voxel_um)
    bv = m.sum() * voxel_um ** 3
    from trabecular.fe.measurements import euler_delta
    euler = float(euler_number(m, connectivity=3))
    delta_chi = euler_delta(m)
    smi = measure_smi(m.astype(np.uint8), voxel_um)["SMI"]
    da, axis, _ = mil_anisotropy(m)
    da_fabric, _, _ = mil_fabric(m)
    xi_z, xi_xy = correlation_function(m, r_max)
    out = {
        "BVTV": bvtv,
        "TbTh_um": float(tb),
        "TbSp_um": float(sp_),
        # Tb.N as the inverse of the mean distance between mid-axes, which is
        # Tb.Th + Tb.Sp for plates (model-independent; Bouxsein et al. 2010).
        # The older plate-model value BV/TV / Tb.Th is kept for comparison.
        "TbN_per_mm": float(1000.0 / (tb + sp_)) if (tb + sp_) > 0 else 0.0,
        "TbN_plate_per_mm": float(bvtv / (tb / 1000.0)) if tb > 0 else 0.0,
        "BSBV_per_mm": float(bs / bv * 1000.0) if bv > 0 else 0.0,
        # BoneJ's Conn.D: Euler characteristic corrected for the faces of the
        # volume (Odgaard and Gundersen, 1993); the uncorrected value is kept
        "ConnD_per_mm3": float((1.0 - delta_chi) / tv_mm3),
        "ConnD_raw_per_mm3": float((1.0 - euler) / tv_mm3),
        "SMI": float(smi),
        "DA": da,
        "DA_fabric": da_fabric,
        "MIL_axis_z": float(abs(axis[0])),
        "corr_len_xy_um": correlation_length(xi_xy, voxel_um),
        "corr_len_z_um": correlation_length(xi_z, voxel_um),
        "xi_z": xi_z.tolist(),
        "xi_xy": xi_xy.tolist(),
    }
    if fe:
        mb = m
        for _ in range(int(np.log2(max(1, fe_bin)))):
            mb = _bin2(mb)
        out["E_z_rel"] = apparent_modulus(mb, axis=0)
        out["E_x_rel"] = apparent_modulus(mb, axis=2)
    return add_derived(out)


def add_derived(row: dict) -> dict:
    """Ratios and the direction-averaged modulus, from the stored metrics.

    E_mean_rel = (E_axial + 2 E_transverse) / 3 treats the two transverse
    directions as equal (only one is solved).
    """
    if row.get("corr_len_xy_um"):
        row["corr_ratio"] = row["corr_len_z_um"] / row["corr_len_xy_um"]
    if "E_z_rel" in row and "E_x_rel" in row:
        row["E_mean_rel"] = (row["E_z_rel"] + 2.0 * row["E_x_rel"]) / 3.0
        row["E_ratio"] = row["E_z_rel"] / row["E_x_rel"] if row["E_x_rel"] > 0 else float("nan")
    return row


# ── Statistics ───────────────────────────────────────────────────────────────

def wasserstein1(a, b) -> float:
    from scipy.stats import wasserstein_distance
    return float(wasserstein_distance(np.asarray(a, float), np.asarray(b, float)))


def nearest_other_specimen(rows: list, key: str = "specimen") -> list:
    """For each real cube, the index of the most similar cube from another
    specimen (BV/TV and Tb.Th, each scaled by its spread)."""
    bv = np.array([r["BVTV"] for r in rows])
    tb = np.array([r["TbTh_um"] for r in rows])
    z = np.column_stack([(bv - bv.mean()) / (bv.std() or 1), (tb - tb.mean()) / (tb.std() or 1)])
    spec = np.array([r[key] for r in rows])
    out = []
    for i in range(len(rows)):
        d = np.linalg.norm(z - z[i], axis=1)
        d[spec == spec[i]] = np.inf
        out.append(int(np.argmin(d)))
    return out


def classifier_accuracy(X_real: np.ndarray, X_syn: np.ndarray, groups_real=None,
                        n_repeats: int = 10, seed: int = 0) -> float:
    """Classifier two-sample test: cross-validated accuracy of a logistic
    regression telling real from synthetic (0.5 = indistinguishable).

    Real cubes from one specimen are kept in the same fold (with their
    paired synthetic cubes) so the classifier cannot win by recognising a
    specimen.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.vstack([X_real, X_syn])
    y = np.r_[np.zeros(len(X_real)), np.ones(len(X_syn))]
    g = np.r_[groups_real, groups_real] if groups_real is not None else np.r_[np.arange(len(X_real)), np.arange(len(X_syn))]
    accs = []
    rng = np.random.default_rng(seed)
    uniq = np.unique(g)
    for _ in range(n_repeats):
        perm = dict(zip(uniq, rng.permutation(len(uniq))))
        gg = np.array([perm[v] for v in g])
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        correct = 0
        for tr, te in GroupKFold(n_splits=min(5, len(uniq))).split(X, y, gg):
            clf.fit(X[tr], y[tr])
            correct += int((clf.predict(X[te]) == y[te]).sum())
        accs.append(correct / len(y))
    return float(np.mean(accs))


def compare(real: list, synth: dict, metrics=JUDGED + CALIBRATED + REPORTED + ISOTROPIC[-1:] + ANISOTROPY[1:],
            groups=None) -> dict:
    """Summary statistics of each method against the real cubes.

    real  : list of metric dicts, one per real cube
    synth : {method: list of metric dicts, paired one-to-one with ``real``}

    For every method and metric: mean and SD, standardised mean difference
    (in real SDs), Wasserstein-1 distance in real SDs, and the median paired
    relative error. Also the mean |standardised difference| over the judged
    metrics, the paired L2 distance between correlation curves, and the
    classifier two-sample accuracy on the judged metrics; the same two
    scores on the direction-independent subset (ISOTROPIC); and the mean
    |standardised difference| on the anisotropy measures.
    """
    out = {"metrics": {}, "overall": {}}
    R = {k: np.array([r[k] for r in real], float) for k in metrics if k in real[0]}
    for meth, rows in synth.items():
        res = {}
        for k, rv in R.items():
            sv = np.array([r[k] for r in rows], float)
            sd = rv.std(ddof=1) if len(rv) > 1 else 1.0
            sd = sd if sd > 0 else 1.0
            res[k] = {
                "real_mean": float(rv.mean()), "real_sd": float(rv.std(ddof=1)),
                "mean": float(sv.mean()), "sd": float(sv.std(ddof=1)),
                "smd": float((sv.mean() - rv.mean()) / sd),
                "w1_sd": wasserstein1(sv, rv) / sd,
                "paired_rel_err": float(np.median(np.abs(sv - rv) / np.maximum(np.abs(rv), 1e-12))),
            }
        out["metrics"][meth] = res
        judged = [k for k in JUDGED if k in res]
        iso = [k for k in ISOTROPIC if k in res]
        ani = [k for k in ANISOTROPY if k in res]
        xi = lambda rr, key: np.array([r[key] for r in rr])
        curve = np.sqrt(np.mean((xi(rows, "xi_z") - xi(real, "xi_z")) ** 2 +
                                (xi(rows, "xi_xy") - xi(real, "xi_xy")) ** 2, axis=1))
        Xr = np.column_stack([R[k] for k in judged])
        Xs = np.column_stack([[r[k] for r in rows] for k in judged])
        out["overall"][meth] = {
            "mean_abs_smd": float(np.mean([abs(res[k]["smd"]) for k in judged])),
            "mean_w1_sd": float(np.mean([res[k]["w1_sd"] for k in judged])),
            "median_paired_rel_err": float(np.median([res[k]["paired_rel_err"] for k in judged])),
            "corr_curve_rms": float(np.median(curve)),
            "c2st_accuracy": classifier_accuracy(Xr, Xs, groups),
            "iso_mean_abs_smd": float(np.mean([abs(res[k]["smd"]) for k in iso])),
            "iso_c2st_accuracy": classifier_accuracy(
                np.column_stack([R[k] for k in iso]),
                np.column_stack([[r[k] for r in rows] for k in iso]), groups),
            "aniso_mean_abs_smd": float(np.mean([abs(res[k]["smd"]) for k in ani])) if ani else float("nan"),
        }
    return out
