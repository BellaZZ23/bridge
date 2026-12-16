"""
Loaded case study, part 2: micro-FE of a trabecular region of the porcine
vertebra driven by the displacement measured by DVC on its faces, compared
with the DVC inside the region (the usual validation of bone micro-FE against
DVC; Chen et al., 2017; Costa et al., 2017).

The unloaded crop is smoothed and segmented by Otsu's threshold, binned
(--bin, majority vote) and cut to a box whose faces lie between DVC nodes.
Every bone node on the six faces of the box takes the BRIDGE DVC displacement
interpolated (trilinearly) at its position; linear elastic voxel FE (uniform
tissue, nu = 0.3) gives the displacement inside. Because only displacements
are prescribed and the tissue is uniform, the displacement field does not
depend on the tissue modulus. FE is compared with DVC at the DVC nodes inside
the box: the FE displacement is averaged over the bone nodes of each DVC
sub-volume, and strains of both fields are taken by the same central
differences on the DVC grid.

    python scripts/porcine_case_fe.py --folder data/porcine_vertebra \
        --dvc output/porcine_case --bin 2 --box 71.5 263.5 47.5 191.5 47.5 227.5 --out output/porcine_case

Writes fe_results.json and fig_porcine_fe.png.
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


def segment(gray):
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu
    g = ndi.gaussian_filter(gray.astype(np.float32), 1.0)
    return g > threshold_otsu(g)


def binned(m, f):
    if f == 1:
        return m
    z, y, x = (n // f * f for n in m.shape)
    return m[:z, :y, :x].reshape(z // f, f, y // f, f, x // f, f).mean(axis=(1, 3, 5)) >= 0.5


def solve_dirichlet(mask, bc_fn, nu=0.3, rtol=1e-6):
    """Voxel FE with displacements prescribed on the faces of the box.

    mask: (nz, ny, nx) bool, element grid. bc_fn(points (N, 3) in element
    units, order z, y, x) -> displacements (N, 3) in element units (z, y, x).
    Returns node positions (N, 3, z y x) and displacements (N, 3, z y x).
    """
    import scipy.sparse as sp
    from scipy.ndimage import label
    from trabecular.fe.common import rigid_body_modes, solve_linear
    from trabecular.generator_comparison import _hex8_stiffness
    lab, n = label(mask)
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    m = lab == sizes.argmax()                               # largest 6-connected piece
    nz, ny, nx = m.shape
    ez, ey, ex = np.nonzero(m)
    offs = np.array([[(a >> 2) & 1, (a >> 1) & 1, (a >> 0) & 1] for a in range(8)])
    nk, nj, ni = ez[:, None] + offs[:, 0], ey[:, None] + offs[:, 1], ex[:, None] + offs[:, 2]
    gid = (nk * (ny + 1) + nj) * (nx + 1) + ni
    used, conn = np.unique(gid, return_inverse=True)
    conn = conn.reshape(gid.shape)
    nn = used.size
    Ke = _hex8_stiffness(nu)
    dofs = (3 * conn[:, :, None] + np.arange(3)).reshape(len(conn), 24)
    K = sp.coo_matrix((np.tile(Ke.ravel(), len(conn)),
                       (np.repeat(dofs, 24, axis=1).ravel(), np.tile(dofs, (1, 24)).ravel())),
                      shape=(3 * nn, 3 * nn)).tocsr()
    k_of = used // ((ny + 1) * (nx + 1))
    j_of = (used // (nx + 1)) % (ny + 1)
    i_of = used % (nx + 1)
    pts = np.vstack([k_of, j_of, i_of]).T.astype(float)     # z, y, x (element units)
    face = (k_of == 0) | (k_of == nz) | (j_of == 0) | (j_of == ny) | (i_of == 0) | (i_of == nx)
    u = np.zeros(3 * nn)
    fixed = np.zeros(3 * nn, bool)
    ub = bc_fn(pts[face])                                    # z, y, x
    fn = np.flatnonzero(face)
    for c in range(3):                                       # unknown c = array axis 2 - c
        u[3 * fn + c] = ub[:, 2 - c]
        fixed[3 * fn + c] = True
    free = np.flatnonzero(~fixed)
    rhs = -K[free][:, fixed] @ u[fixed]
    u[free] = solve_linear(K[free][:, free], rhs, rtol=rtol,
                           near_null=rigid_body_modes(pts[:, ::-1].T.copy(), free))
    U = u.reshape(nn, 3)[:, ::-1]                            # z, y, x
    return pts, U, int(m.sum()), int(face.sum())


def main(argv=None):
    from scipy.interpolate import RegularGridInterpolator
    from trabecular.benchmark import strain_from_grid
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--dvc", required=True, help="folder with dvc_fields.npz from porcine_case_dvc.py")
    ap.add_argument("--bin", type=int, default=2)
    ap.add_argument("--box", nargs=6, type=float, required=True,
                    help="z0 z1 y0 y1 x0 x1 in crop voxels (faces between DVC nodes)")
    ap.add_argument("--voxel-um", type=float, default=39.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    F = np.load(Path(a.dvc) / "dvc_fields.npz")
    res = json.loads((Path(a.dvc) / "results.json").read_text())
    u_dvc = F["u_bridge"]                                    # voxels, experiment displacement
    axes = [F["axes_bridge_z"], F["axes_bridge_y"], F["axes_bridge_x"]]
    block, step = res["block"], res["step"]
    gray = np.load(glob.glob(str(Path(a.folder) / "*unloaded*_voi.npy"))[0])
    z0, z1, y0, y1, x0, x1 = a.box
    # voxel i covers [i - 0.5, i + 0.5]; box faces at half-integers
    sl = (slice(int(z0 + 0.5), int(z1 + 0.5)), slice(int(y0 + 0.5), int(y1 + 0.5)), slice(int(x0 + 0.5), int(x1 + 0.5)))
    seg_full = segment(gray)
    m = binned(seg_full[sl], a.bin)
    f = a.bin
    origin = np.array([z0, y0, x0])                         # crop voxel coordinate of node (0, 0, 0)
    interp = [RegularGridInterpolator(axes, u_dvc[d], bounds_error=False, fill_value=None) for d in range(3)]

    def bc(p):                                              # p in element units -> element units
        q = origin + p * f
        return np.stack([g(q) for g in interp], axis=1) / f

    t = time.perf_counter()
    pts, U, n_el, n_face = solve_dirichlet(m, bc)
    secs = time.perf_counter() - t
    q = origin + pts * f                                    # node positions, crop voxels
    Uv = U * f                                              # voxels
    # FE at DVC nodes inside the box: mean over bone nodes of each DVC sub-volume
    inside = [np.flatnonzero((ax - block / 2 >= lo - 1e-6) & (ax + block / 2 <= hi + 1e-6))
              for ax, lo, hi in zip(axes, (z0, y0, x0), (z1, y1, x1))]
    shape = tuple(len(i) for i in inside)
    u_fe = np.full((3,) + shape, np.nan)
    for a_, iz in enumerate(inside[0]):
        sz = np.abs(q[:, 0] - axes[0][iz]) <= block / 2
        for b_, iy in enumerate(inside[1]):
            sy = sz & (np.abs(q[:, 1] - axes[1][iy]) <= block / 2)
            for c_, ix in enumerate(inside[2]):
                s = sy & (np.abs(q[:, 2] - axes[2][ix]) <= block / 2)
                if s.sum() > 20:
                    u_fe[:, a_, b_, c_] = Uv[s].mean(0)
    u_d = u_dvc[np.ix_(range(3), inside[0], inside[1], inside[2])]
    e_fe, e_d = strain_from_grid(u_fe, float(step)), strain_from_grid(u_d, float(step))
    vox = a.voxel_um
    out_r = {"bin": f, "box_crop_voxels": a.box, "elements": n_el, "face_nodes": n_face, "seconds": round(secs, 1),
             "dvc_nodes_compared": int(np.isfinite(u_fe[0]).sum()), "grid": list(shape)}
    for k, n in enumerate("zyx"):
        ok = np.isfinite(u_fe[k]) & np.isfinite(u_d[k])
        d = (u_fe[k] - u_d[k])[ok] * vox
        out_r[f"u{n}"] = {"rmse_um": float(np.sqrt(np.mean(d ** 2))), "bias_um": float(d.mean()),
                          "r": float(np.corrcoef(u_fe[k][ok], u_d[k][ok])[0, 1]),
                          "range_dvc_um": float(np.ptp(u_d[k][ok]) * vox)}
    inner = (slice(1, -1),) * 3
    for c in ("ezz", "eyy", "exx"):
        x_, y_ = e_d[c][inner].ravel(), e_fe[c][inner].ravel()
        ok = np.isfinite(x_) & np.isfinite(y_)
        out_r[c] = {"n": int(ok.sum()), "dvc_mean": float(x_[ok].mean()), "fe_mean": float(y_[ok].mean()),
                    "dvc_sd": float(x_[ok].std()), "fe_sd": float(y_[ok].std()),
                    "rmse": float(np.sqrt(np.mean((x_[ok] - y_[ok]) ** 2))),
                    "r": float(np.corrcoef(x_[ok], y_[ok])[0, 1]) if ok.sum() > 2 else None}
    print(json.dumps(out_r, indent=1))
    (out / "fe_results.json").write_text(json.dumps(out_r, indent=1))
    np.savez_compressed(out / "fe_fields.npz", u_fe=u_fe, u_dvc=u_d, ezz_fe=e_fe["ezz"], ezz_dvc=e_d["ezz"])

    from paper_figures import fig16b       # micro-FE against DVC displacement (strain still in fe_results.json)
    fig16b(Path(a.dvc), out, out / "fig_porcine_fe.png", letter=None)


if __name__ == "__main__":
    main()
