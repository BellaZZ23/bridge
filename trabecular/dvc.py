"""
trabecular.dvc
==============
Known-deformation apply + recover + score.

The foundation of the validation loop: impose a KNOWN displacement field on a
synthetic volume, generate the deformed volume, recover the field with the
phase-correlation DVC, and score recovered-vs-known. Because you imposed the
field, you have per-voxel ground truth -- the first honest accuracy number for
the pipeline.

Convention
----------
volume shape S = (a0, a1, a2)   (e.g. (nz, ny, nx))
displacement field  u  has shape (ndim, *S), in VOXEL units:
    u[d][idx] = displacement along axis d at voxel idx.
Warping is backward-mapped:  deformed[q] = reference[q - u[q]]   (no holes).

Uses only numpy + scipy + scikit-image (all already in requirements).
"""

import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter


# ---------------------------------------------------------------------------
# 1. apply a known deformation
# ---------------------------------------------------------------------------
def warp_volume(volume, u, order=1, mode="nearest"):
    """Return the deformed volume: deformed[q] = volume[q - u[q]]."""
    volume = np.asarray(volume, float)
    S = volume.shape
    grid = np.indices(S, dtype=float)          # (ndim, *S)
    coords = grid - np.asarray(u, float)       # backward map
    return map_coordinates(volume, coords, order=order, mode=mode)


# ---------------------------------------------------------------------------
# 2. analytic ground-truth displacement fields
# ---------------------------------------------------------------------------
def uniform_strain_field(S, axis, strain):
    """Uniform strain ``strain`` along ``axis`` (constant displacement gradient).
    u_axis(x) = strain * x_axis  ->  d(u)/dx = strain everywhere."""
    ndim = len(S)
    u = np.zeros((ndim, *S), dtype=float)
    grid = np.indices(S, dtype=float)
    u[axis] = strain * grid[axis]
    return u


def shear_field(S, u_axis, grad_axis, gamma):
    """Simple shear: displacement along u_axis grows with position along grad_axis.
    u_{u_axis}(x) = gamma * x_{grad_axis}."""
    ndim = len(S)
    u = np.zeros((ndim, *S), dtype=float)
    grid = np.indices(S, dtype=float)
    u[u_axis] = gamma * grid[grad_axis]
    return u


def bending_field(S, u_axis, grad_axis, amplitude):
    """Quadratic 'bending': u_{u_axis}(x) = amplitude * (x_{grad_axis}/L)^2 * L."""
    ndim = len(S)
    u = np.zeros((ndim, *S), dtype=float)
    grid = np.indices(S, dtype=float)
    L = S[grad_axis]
    u[u_axis] = amplitude * (grid[grad_axis] / L) ** 2 * L
    return u


def smooth_random_field(S, sigma=6.0, amplitude=1.0, seed=0):
    """Smooth divergence-ish random field for a realistic non-analytic test."""
    rng = np.random.default_rng(seed)
    ndim = len(S)
    u = np.stack([gaussian_filter(rng.standard_normal(S), sigma) for _ in range(ndim)])
    u /= (np.abs(u).max() + 1e-8)
    return u * amplitude


# ---------------------------------------------------------------------------
# 3. DVC recovery  (per-block sub-pixel phase correlation, outlier-rejected)
# ---------------------------------------------------------------------------
def _refine_translation(ref_block, coeffs, sl, d0, iters=12, tol=1e-3):
    """Gauss-Newton refinement of a block translation d so that
    deformed(x + d) matches reference(x) over the block (means removed).
    ``coeffs`` are the cubic-spline coefficients of the deformed scan."""
    from scipy.ndimage import map_coordinates
    grid = np.mgrid[tuple(slice(s.start, s.stop) for s in sl)].astype(float)
    r0 = ref_block - ref_block.mean()
    d = np.asarray(d0, dtype=float).copy()
    for _ in range(int(iters)):
        coords = grid + d.reshape(-1, *([1] * ref_block.ndim))
        w = map_coordinates(coeffs, coords, order=3, mode="nearest", prefilter=False)
        g = np.gradient(w)
        J = np.stack([gi.ravel() for gi in g], axis=1)
        res = (w - w.mean()).ravel() - r0.ravel()
        JtJ = J.T @ J
        if not np.all(np.isfinite(JtJ)) or np.linalg.cond(JtJ) > 1e8:
            return d
        step = np.linalg.solve(JtJ, J.T @ res)
        d = d - step
        if not np.all(np.isfinite(d)):
            return None
        if np.abs(step).max() < tol:
            break
    return d


def normalised_median_test(disp_grid, threshold=2.0, eps=0.1):
    """Westerweel & Scarano (2005) universal outlier detection on a vector grid.

    For each vector, compare it with the median of its neighbours (3 x 3 x 3,
    centre excluded), normalised by the median spread of those neighbours
    plus ``eps`` voxels. Interior vectors whose residual exceeds
    ``threshold`` in any component are replaced by the neighbour median.
    NaNs (rejected blocks) and vectors on the edge of the grid are left as
    they are.
    """
    from scipy.ndimage import generic_filter
    g = np.array(disp_grid, dtype=float)
    ndim = g.shape[0]
    fp = np.ones((3,) * (g.ndim - 1), bool)
    fp[(1,) * (g.ndim - 1)] = False
    bad = np.zeros(g.shape[1:], bool)
    meds = []
    for d in range(ndim):
        comp = g[d]
        med = generic_filter(comp, lambda v: np.nanmedian(v) if np.isfinite(v).any() else np.nan,
                             footprint=fp, mode="constant", cval=np.nan)

        def spread(v, _c=comp):
            v = v[np.isfinite(v)]
            if v.size < 2:
                return np.nan
            return np.median(np.abs(v - np.median(v)))
        rm = generic_filter(comp, spread, footprint=fp, mode="constant", cval=np.nan)
        r = np.abs(comp - med) / (rm + eps)
        bad |= np.isfinite(r) & (r > threshold)
        meds.append(med)
    # Vectors on the edge of the grid only have neighbours on one side, so in
    # a displacement gradient their neighbour median is biased; leave them.
    interior = np.zeros(g.shape[1:], bool)
    interior[tuple(slice(1, -1) for _ in range(g.ndim - 1))] = True
    bad &= interior
    for d in range(ndim):
        g[d] = np.where(bad & np.isfinite(meds[d]), meds[d], g[d])
    return g


def recover_displacement(ref, defd, block=24, step=12, upsample=20, mask=None,
                         max_shift=None, reject_outliers=True, window=False,
                         fill="linear", refine=True, refine_iters=12):
    """Estimate the displacement field by matching sub-volumes between ref and
    defd. Returns (centers, disps, dense_u); disps in VOXEL units.

    Settled defaults (verified on the round-trip test):
      * block=24  -- larger blocks carry more texture -> lower error, coarser grid
      * reject_outliers -- 3x3 median over the block grid drops isolated bad matches
      * window=False -- a Hann window HURT on uniformly-textured blocks (removes
        signal with no edge-leakage to suppress). Try window=True on real
        trabecular data where block boundaries cut through structure; measure it.
    Sub-pixel accuracy comes from ``upsample``. This is a reference DVC -- if you
    later add a dedicated matcher, keep this signature and the loop still works.

    ``refine`` (default True) polishes each block's estimate with a few
    Gauss-Newton (Lucas-Kanade) steps on a cubic-spline interpolation of the
    deformed scan. Upsampled phase correlation alone is biased towards whole
    and half voxels ("peak locking"); a 0.4-voxel shift read as about 0.25.

    ``reject_outliers``: True (default) applies the normalised median test of
    Westerweel and Scarano (2005) and replaces only the vectors that fail it
    by the median of their neighbours; "median" applies a 3 x 3 x 3 median
    filter to every vector (the behaviour before October 2026, which also
    smooths good data); False keeps everything.

    ``fill`` sets how the dense field is built from the block grid:
      * "linear"  -- (default) trilinear interpolation between block centres,
        extended linearly beyond the outermost centres. Exact for a uniform
        strain.
      * "nearest" -- each voxel takes the value of the nearest block centre
        (piecewise constant; the behaviour before October 2026)
    """
    from skimage.registration import phase_cross_correlation
    from scipy.ndimage import median_filter
    import itertools
    ref = np.asarray(ref, float)
    defd = np.asarray(defd, float)
    S = ref.shape
    ndim = ref.ndim
    if max_shift is None:
        max_shift = block / 2.0

    win = None
    if window:
        w = np.hanning(block)
        win = w
        for _ in range(ndim - 1):
            win = np.multiply.outer(win, w)

    axes_centers = [list(range(block // 2, S[d] - block // 2, step)) for d in range(ndim)]
    coeffs = None
    if refine:
        from scipy.ndimage import spline_filter
        coeffs = spline_filter(defd, order=3, mode="nearest")
    grid_shape = tuple(len(a) for a in axes_centers)
    disp_grid = np.full((ndim, *grid_shape), np.nan)

    for gi, c in zip(itertools.product(*[range(n) for n in grid_shape]),
                     itertools.product(*axes_centers)):
        sl = tuple(slice(ci - block // 2, ci + block // 2) for ci in c)
        rb, db = ref[sl], defd[sl]
        if mask is not None and mask[sl].mean() < 0.25:
            continue
        if rb.std() < 1e-6 or db.std() < 1e-6:
            continue
        a_, b_ = (rb * win, db * win) if win is not None else (rb, db)
        shift, _, _ = phase_cross_correlation(a_, b_, upsample_factor=upsample)
        # phase_cross_correlation(ref, moving) returns the shift that moves the
        # deformed block BACK onto the reference, i.e. minus the displacement.
        # (This used to store +shift, so recovered fields had the wrong sign;
        # a pure 2-voxel translation came back as -2.)
        if np.any(np.abs(shift) > max_shift):
            continue
        d_est = -np.asarray(shift, dtype=float)
        if refine:
            d_est = _refine_translation(rb, coeffs, sl, d_est, refine_iters)
            if d_est is None or np.any(np.abs(d_est) > max_shift):
                continue
        disp_grid[(slice(None), *gi)] = d_est

    if reject_outliers == "median" and np.isfinite(disp_grid).any():
        for d in range(ndim):
            comp = disp_grid[d]
            filled = np.where(np.isfinite(comp), comp, np.nanmedian(comp))
            sm = median_filter(filled, size=3, mode="nearest")
            disp_grid[d] = np.where(np.isfinite(comp), sm, np.nan)
    elif reject_outliers and np.isfinite(disp_grid).any():
        disp_grid = normalised_median_test(disp_grid)

    centers, disps = [], []
    for gi, c in zip(itertools.product(*[range(n) for n in grid_shape]),
                     itertools.product(*axes_centers)):
        v = disp_grid[(slice(None), *gi)]
        if np.all(np.isfinite(v)):
            centers.append(c)
            disps.append(v.copy())
    centers = np.array(centers)
    disps = np.array(disps)

    dense_u = np.zeros((ndim, *S), dtype=float)
    if len(centers) and fill == "linear" and min(grid_shape) >= 2:
        from scipy.interpolate import RegularGridInterpolator, NearestNDInterpolator
        from scipy.ndimage import distance_transform_edt
        grid = np.indices(S).reshape(ndim, -1).T.astype(float)
        for d in range(ndim):
            comp = disp_grid[d].copy()
            bad = ~np.isfinite(comp)
            if bad.any():
                # rejected blocks take the value of the nearest accepted block
                idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
                comp = comp[tuple(idx)]
            # A block of even size b spans [c - b/2, c + b/2), so its true
            # centre is half a voxel below the label c.
            off = 0.5 if block % 2 == 0 else 0.0
            interp = RegularGridInterpolator(
                [np.asarray(a, float) - off for a in axes_centers], comp,
                method="linear", bounds_error=False, fill_value=None)
            dense_u[d] = interp(grid).reshape(S)
    elif len(centers):
        if fill not in ("nearest", "linear"):
            raise ValueError(f"fill must be 'nearest' or 'linear', got {fill!r}")
        from scipy.interpolate import NearestNDInterpolator
        grid = np.indices(S).reshape(ndim, -1).T
        for d in range(ndim):
            interp = NearestNDInterpolator(centers, disps[:, d])
            dense_u[d] = interp(grid).reshape(S)
    return centers, disps, dense_u


# ---------------------------------------------------------------------------
# 4. scoring
# ---------------------------------------------------------------------------
def displacement_rmse(u_true, u_est, mask=None, voxel_um=None):
    """RMSE of displacement-vector magnitude error. Returns dict (voxels, [um])."""
    diff = np.asarray(u_true, float) - np.asarray(u_est, float)   # (ndim,*S)
    mag2 = np.sum(diff ** 2, axis=0)                              # (*S,)
    if mask is not None:
        mag2 = mag2[mask > 0]
    rmse_vox = float(np.sqrt(np.mean(mag2)))
    out = {"rmse_voxels": rmse_vox}
    if voxel_um is not None:
        out["rmse_um"] = rmse_vox * voxel_um
    return out


def sample_field_at_points(u, points):
    """Sample a (ndim,*S) field at integer voxel ``points`` (n,ndim)."""
    pts = np.round(points).astype(int)
    S = u.shape[1:]
    for d in range(len(S)):
        pts[:, d] = np.clip(pts[:, d], 0, S[d] - 1)
    idx = tuple(pts[:, d] for d in range(len(S)))
    return np.stack([u[d][idx] for d in range(u.shape[0])], axis=1)
