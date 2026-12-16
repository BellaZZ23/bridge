"""
trabecular.benchmark
====================
Benchmark the DVC module on public datasets (for example the DVC Challenge
foam and wood scans) and compare it with other DVC codes run on the same
images.

Absolute accuracy can differ between codes for good reasons (subset size,
shape functions, interpolation), so the comparison is made on the
DISTRIBUTIONS of displacement and strain, plus, where another code's points
are available, a point-by-point difference. When the imposed deformation is
known (a rigid shift or a uniform strain), errors against it are reported too.

Typical use from the command line (see scripts/dvc_benchmark.py):

    python scripts/dvc_benchmark.py --ref ref.tif --def def.tif \\
        --voxel-um 20 --block 32 --step 16 \\
        --compare other_code.csv --label "Other code" --out results/foam

Everything here works without Streamlit.

Conventions
-----------
Volumes are (Z, Y, X). Displacement grids are (3, nz, ny, nx) in voxels with
component 0 = z, 1 = y, 2 = x. Strain components are small-strain tensor
components; shear is tensor shear (half the engineering value).
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

COMPONENTS_U = ("uz", "uy", "ux")
COMPONENTS_E = ("ezz", "eyy", "exx", "eyz", "exz", "exy")


# ── Reading volumes ──────────────────────────────────────────────────────────

def _natural_key(name: str):
    import re
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(name))]


def read_volume(path, shape=None, dtype=None, byteorder: str = "<", offset: int = 0,
                key: str | None = None) -> np.ndarray:
    """Read a 3-D scan as (Z, Y, X).

    Supported: .npy; a multi-page .tif/.tiff; a folder of 2-D TIFF slices
    (natural name order); .raw/.bin/.vol (needs ``shape`` as (Z, Y, X) and
    ``dtype``); .nii/.nii.gz; .mat (MATLAB, including v7.3) and .h5/.hdf5
    (``key`` names the variable, otherwise the largest 3-D array is used).
    """
    path = Path(path)
    if path.is_dir():
        import tifffile
        files = sorted((p for p in path.iterdir() if p.suffix.lower() in (".tif", ".tiff")),
                       key=lambda p: _natural_key(p.name))
        if not files:
            raise ValueError(f"no TIFF slices in {path}")
        return np.stack([tifffile.imread(str(p)) for p in files], axis=0)
    name = path.name.lower()
    if name.endswith(".npy"):
        return np.load(path, mmap_mode="r")
    if name.endswith((".tif", ".tiff")):
        import tifffile
        vol = tifffile.imread(str(path))
        if vol.ndim != 3:
            raise ValueError(f"{path.name} is not a 3-D stack (shape {vol.shape})")
        return vol
    if name.endswith((".raw", ".bin", ".vol")):
        if shape is None or dtype is None:
            raise ValueError("a raw file needs shape=(Z, Y, X) and dtype")
        dt = np.dtype(dtype).newbyteorder(byteorder)
        return np.memmap(path, dtype=dt, mode="r", offset=offset, shape=tuple(shape))
    if name.endswith((".nii", ".nii.gz")):
        import nibabel as nib
        data = np.asarray(nib.load(str(path)).dataobj)
        return np.transpose(data, (2, 1, 0)) if data.ndim == 3 else data
    if name.endswith(".mat"):
        return _read_mat(path, key)
    if name.endswith((".h5", ".hdf5")):
        return _read_h5(path, key)
    raise ValueError(f"unsupported file type: {path.name}")


def _largest_3d(items):
    best = None
    for k, v in items:
        if getattr(v, "ndim", 0) == 3 and (best is None or v.size > best[1].size):
            best = (k, v)
    if best is None:
        raise ValueError("no 3-D array found in the file")
    return best


def _read_mat(path: Path, key):
    try:
        from scipy.io import loadmat
        data = loadmat(str(path))
        items = [(k, v) for k, v in data.items() if not k.startswith("__")]
        k, v = (key, data[key]) if key else _largest_3d(items)
        # MATLAB stores (rows=Y, cols=X, pages=Z); return (Z, Y, X)
        return np.transpose(np.asarray(v), (2, 0, 1))
    except NotImplementedError:                       # v7.3 files are HDF5
        return _read_h5(path, key, matlab=True)


def _read_h5(path: Path, key, matlab: bool = False):
    import h5py
    with h5py.File(str(path), "r") as f:
        items = []
        f.visititems(lambda n, o: items.append((n, o)) if isinstance(o, h5py.Dataset) else None)
        k, ds = (key, f[key]) if key else _largest_3d(items)
        arr = np.asarray(ds)
    # MATLAB v7.3 stores arrays transposed: (Z, X, Y) on disk -> (Z, Y, X)
    return np.transpose(arr, (0, 2, 1)) if matlab else arr


def parse_crop(text: str | None):
    """'z0:z1,y0:y1,x0:x1' -> tuple of slices (empty parts mean the full axis)."""
    if not text:
        return (slice(None),) * 3
    parts = text.split(",")
    if len(parts) != 3:
        raise ValueError("crop must look like z0:z1,y0:y1,x0:x1")
    out = []
    for p in parts:
        a, _, b = p.partition(":")
        out.append(slice(int(a) if a else None, int(b) if b else None))
    return tuple(out)


# ── Running the DVC on a regular grid ────────────────────────────────────────

@dataclass
class DVCResult:
    axes: list                    # true block-centre coordinates along z, y, x (voxels)
    u: np.ndarray                 # (3, nz, ny, nx) displacement in voxels, NaN where rejected
    step: float                   # grid spacing in voxels
    strain: dict = field(default_factory=dict)   # component -> (nz, ny, nx)

    def points(self) -> np.ndarray:
        g = np.meshgrid(*self.axes, indexing="ij")
        return np.stack([a.ravel() for a in g], axis=1)       # (n, 3) as z, y, x


def run_dvc(ref, defd, block: int = 24, step: int = 12, mask=None, upsample: int = 20,
            reject_outliers=True, refine: bool = True) -> DVCResult:
    """Run trabecular.dvc block matching and return the displacement grid and strains."""
    from trabecular.dvc import recover_displacement

    ref = np.asarray(ref, dtype=np.float32)
    defd = np.asarray(defd, dtype=np.float32)
    S = ref.shape
    labels = [np.arange(block // 2, S[d] - block // 2, step, dtype=float) for d in range(3)]
    if min(len(a) for a in labels) < 1:
        raise ValueError(f"volume {S} is too small for block {block}")
    # an even-sized block labelled c covers [c - b/2, c + b/2): centre c - 0.5
    axes = [a - (0.5 if block % 2 == 0 else 0.0) for a in labels]
    centers, disps, _ = recover_displacement(ref, defd, block=block, step=step, mask=mask,
                                             upsample=upsample, reject_outliers=reject_outliers,
                                             refine=refine)
    u = np.full((3, *[len(a) for a in axes]), np.nan)
    if len(centers):
        idx = [np.rint((np.asarray(centers)[:, d] - block // 2) / step).astype(int) for d in range(3)]
        for d in range(3):
            u[d][idx[0], idx[1], idx[2]] = np.asarray(disps)[:, d]
    res = DVCResult(axes=axes, u=u, step=float(step))
    res.strain = strain_from_grid(u, step)
    return res


def strain_from_grid(u: np.ndarray, step: float) -> dict:
    """Small-strain tensor from a displacement grid by central differences."""
    if min(u.shape[1:]) < 2:
        return {}
    g = [np.gradient(u[i], float(step), axis=(0, 1, 2)) for i in range(3)]   # g[i][j] = du_i/dx_j
    return {
        "ezz": g[0][0], "eyy": g[1][1], "exx": g[2][2],
        "eyz": 0.5 * (g[1][0] + g[0][1]),
        "exz": 0.5 * (g[2][0] + g[0][2]),
        "exy": 0.5 * (g[2][1] + g[1][2]),
    }


# ── Other codes' results ─────────────────────────────────────────────────────

_ALIASES = {
    "x": ("x", "x_vox", "x_voxel", "xpos", "pos_x", "x0", "i"),
    "y": ("y", "y_vox", "y_voxel", "ypos", "pos_y", "y0", "j"),
    "z": ("z", "z_vox", "z_voxel", "zpos", "pos_z", "z0", "k"),
    "ux": ("ux", "u", "dx", "disp_x", "u_x", "displacement_x"),
    "uy": ("uy", "v", "dy", "disp_y", "u_y", "displacement_y"),
    "uz": ("uz", "w", "dz", "disp_z", "u_z", "displacement_z"),
    "exx": ("exx", "e_xx", "eps_xx", "strain_xx"),
    "eyy": ("eyy", "e_yy", "eps_yy", "strain_yy"),
    "ezz": ("ezz", "e_zz", "eps_zz", "strain_zz"),
    "exy": ("exy", "e_xy", "eps_xy", "strain_xy"),
    "exz": ("exz", "e_xz", "eps_xz", "strain_xz"),
    "eyz": ("eyz", "e_yz", "eps_yz", "strain_yz"),
}


def load_points(path, scale: float = 1.0) -> dict:
    """Read another code's results from a CSV/TSV/space-separated table.

    Needs columns for position (x, y, z) and displacement (ux, uy, uz); common
    alternative names are recognised (u/v/w, dx/dy/dz, disp_x ...). Strain
    columns (exx ... eyz) are used when present. Positions and displacements
    are divided by ``scale`` (use the voxel size if they are in physical
    units, so everything ends up in voxels). Returns a dict of 1-D arrays.
    """
    path = Path(path)
    text = path.read_text().splitlines()
    lines = [ln for ln in text if ln.strip() and not ln.lstrip().startswith("#")]
    delim = "," if "," in lines[0] else ("\t" if "\t" in lines[0] else None)
    header = [h.strip().strip('"').lower() for h in (lines[0].split(delim) if delim else lines[0].split())]
    rows = [ln.split(delim) if delim else ln.split() for ln in lines[1:]]
    data = np.array([[float(v) for v in r] for r in rows if len(r) == len(header)])
    out = {}
    for name, alias in _ALIASES.items():
        for a in alias:
            if a in header:
                out[name] = data[:, header.index(a)]
                break
    missing = [c for c in ("x", "y", "z", "ux", "uy", "uz") if c not in out]
    if missing:
        raise ValueError(f"{path.name}: no column for {', '.join(missing)} (found {header})")
    for c in ("x", "y", "z", "ux", "uy", "uz"):
        out[c] = out[c] / float(scale)
    return out


# ── Comparing distributions ──────────────────────────────────────────────────

def describe(values) -> dict:
    v = np.asarray(values, dtype=float).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    p = np.percentile(v, [5, 25, 50, 75, 95])
    return {"n": int(v.size), "mean": float(v.mean()), "std": float(v.std()),
            "p5": float(p[0]), "p25": float(p[1]), "median": float(p[2]),
            "p75": float(p[3]), "p95": float(p[4])}


def compare_distributions(a, b) -> dict:
    """How different two samples are: Wasserstein-1 distance (same units as
    the data), Kolmogorov-Smirnov statistic (0 = same shape, 1 = disjoint),
    and the differences in mean, spread and median."""
    from scipy.stats import ks_2samp, wasserstein_distance
    a = np.asarray(a, float).ravel(); a = a[np.isfinite(a)]
    b = np.asarray(b, float).ravel(); b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return {"n_a": int(a.size), "n_b": int(b.size)}
    return {"n_a": int(a.size), "n_b": int(b.size),
            "wasserstein": float(wasserstein_distance(a, b)),
            "ks": float(ks_2samp(a, b).statistic),
            "mean_diff": float(a.mean() - b.mean()),
            "std_ratio": float(a.std() / b.std()) if b.std() > 0 else float("nan"),
            "median_diff": float(np.median(a) - np.median(b))}


def sample_grid(res: DVCResult, points_zyx: np.ndarray, which: str = "u") -> np.ndarray:
    """Interpolate our displacement grid (or a strain component) at given points."""
    from scipy.interpolate import RegularGridInterpolator
    pts = np.asarray(points_zyx, float)
    if which == "u":
        return np.stack([RegularGridInterpolator(res.axes, res.u[d], bounds_error=False,
                                                 fill_value=np.nan)(pts) for d in range(3)], axis=1)
    return RegularGridInterpolator(res.axes, res.strain[which], bounds_error=False,
                                   fill_value=np.nan)(pts)


# ── Known deformations ───────────────────────────────────────────────────────

def truth_at(points_zyx: np.ndarray, translation=None, strain=None, origin=None) -> np.ndarray:
    """Imposed displacement at points: a rigid ``translation`` (dz, dy, dx) and/or
    a uniform ``strain`` given as {axis: value} about ``origin`` (z, y, x)."""
    pts = np.asarray(points_zyx, float)
    u = np.zeros_like(pts)
    if translation is not None:
        u += np.asarray(translation, float)[None, :]
    if strain:
        o = np.zeros(3) if origin is None else np.asarray(origin, float)
        for axis, value in strain.items():
            u[:, int(axis)] += float(value) * (pts[:, int(axis)] - o[int(axis)])
    return u


# ── Whole benchmark ──────────────────────────────────────────────────────────

def benchmark(res: DVCResult, others: dict | None = None, voxel_um: float | None = None,
              translation=None, strain=None, origin=None) -> dict:
    """Collect statistics for our result, each other code, and the comparisons."""
    report = {"ours": {"displacement": {}, "strain": {}}, "others": {}, "truth": None}
    for d, name in enumerate(COMPONENTS_U):
        report["ours"]["displacement"][name] = describe(res.u[d])
    for name in COMPONENTS_E:
        if name in res.strain:
            report["ours"]["strain"][name] = describe(res.strain[name])
    valid = np.isfinite(res.u).all(axis=0)
    report["ours"]["blocks"] = {"total": int(valid.size), "matched": int(valid.sum())}

    pts = res.points()
    if translation is not None or strain:
        t = truth_at(pts, translation, strain, origin)
        ours = np.stack([res.u[d].ravel() for d in range(3)], axis=1)
        ok = np.isfinite(ours).all(axis=1)
        err = np.linalg.norm(ours[ok] - t[ok], axis=1)
        report["truth"] = {"translation": None if translation is None else list(map(float, translation)),
                           "strain": strain, "rmse_vox": float(np.sqrt(np.mean(err ** 2))) if err.size else None,
                           "max_err_vox": float(err.max()) if err.size else None,
                           "bias_vox": (ours[ok] - t[ok]).mean(axis=0).tolist() if err.size else None}

    for label, pts_other in (others or {}).items():
        entry = {"displacement": {}, "strain": {}, "pointwise": {}}
        for name in COMPONENTS_U:
            d = COMPONENTS_U.index(name)
            entry["displacement"][name] = {"theirs": describe(pts_other[name]),
                                           "compare": compare_distributions(res.u[d], pts_other[name])}
        for name in COMPONENTS_E:
            if name in pts_other and name in res.strain:
                entry["strain"][name] = {"theirs": describe(pts_other[name]),
                                         "compare": compare_distributions(res.strain[name], pts_other[name])}
        # point by point, at their positions
        their_pts = np.stack([pts_other["z"], pts_other["y"], pts_other["x"]], axis=1)
        ours_there = sample_grid(res, their_pts)
        theirs_u = np.stack([pts_other[c] for c in COMPONENTS_U], axis=1)
        ok = np.isfinite(ours_there).all(axis=1)
        if ok.any():
            diff = ours_there[ok] - theirs_u[ok]
            entry["pointwise"] = {"n": int(ok.sum()),
                                  "rms_diff_vox": float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))),
                                  "per_component_rms_vox": dict(zip(COMPONENTS_U,
                                                                    np.sqrt(np.mean(diff ** 2, axis=0)).tolist()))}
        report["others"][label] = entry
    if voxel_um:
        report["voxel_um"] = float(voxel_um)
    return report


def write_report(report: dict, res: DVCResult, out_dir, others: dict | None = None) -> list:
    """Write summary.json, summary.csv, our grid (ours_points.csv) and a
    distribution figure. Returns the paths written."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []

    p = out / "summary.json"
    p.write_text(json.dumps(report, indent=2))
    written.append(p)

    p = out / "summary.csv"
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "source", "n", "mean", "std", "median", "p5", "p95",
                    "wasserstein_vs_ours", "ks_vs_ours"])
        for kind, comps in (("displacement", COMPONENTS_U), ("strain", COMPONENTS_E)):
            for c in comps:
                s = report["ours"][kind].get(c)
                if s and s.get("n"):
                    w.writerow([c, "ours", s["n"], s["mean"], s["std"], s["median"], s["p5"], s["p95"], "", ""])
                for label, entry in report["others"].items():
                    e = entry[kind].get(c)
                    if e and e["theirs"].get("n"):
                        t, cmp_ = e["theirs"], e["compare"]
                        w.writerow([c, label, t["n"], t["mean"], t["std"], t["median"], t["p5"], t["p95"],
                                    cmp_.get("wasserstein", ""), cmp_.get("ks", "")])
    written.append(p)

    p = out / "ours_points.csv"
    pts = res.points()
    cols = [res.u[d].ravel() for d in range(3)] + [res.strain[c].ravel() for c in COMPONENTS_E if c in res.strain]
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["z", "y", "x", "uz", "uy", "ux"] + [c for c in COMPONENTS_E if c in res.strain])
        for i in range(pts.shape[0]):
            w.writerow([*pts[i].tolist(), *[float(c[i]) for c in cols]])
    written.append(p)

    try:
        written.append(_plot(report, res, others or {}, out / "distributions.png"))
    except Exception:                                   # plotting must never fail the run
        pass
    return written


def _plot(report, res, others, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(COMPONENTS_U) + [c for c in ("ezz", "eyy", "exx") if c in res.strain]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, name in zip(axes.ravel(), names):
        ours = (res.u[COMPONENTS_U.index(name)] if name in COMPONENTS_U else res.strain[name]).ravel()
        ours = ours[np.isfinite(ours)]
        series = [("ours", ours)] + [(lab, np.asarray(o[name])) for lab, o in others.items() if name in o]
        allv = np.concatenate([s for _, s in series if s.size])
        if allv.size == 0:
            continue
        lo, hi = np.percentile(allv, [1, 99])
        bins = np.linspace(lo, hi if hi > lo else lo + 1e-9, 40)
        for lab, s in series:
            ax.hist(s, bins=bins, histtype="step", density=True, linewidth=1.6, label=lab)
        ax.set_title(name + (" (voxels)" if name in COMPONENTS_U else ""))
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Displacement and strain distributions")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
