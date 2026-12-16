"""
Quantum-bridge analysis: how well do different reductions keep the
information in trabecular bone data, and can the data be recovered?

  1. Two groups of synthetic cubes (low and high BV/TV), N per group.
  2. Features: morphometrics, or the image at 12^3.
  3. Reductions to two components: PCA and UMAP. Score: cross-validated
     accuracy of a logistic regression separating the groups from the two
     components, and the silhouette of the groups; run time.
  4. Mechanical data: cubes of a micro-FE strain field (von Mises) on a
     larger synthetic volume, reduced the same way (coloured by local BV/TV).
  5. Going back: reconstruction error of image features against the number
     of PCA components kept, and example reconstructions.

    python scripts/bridge_analysis.py --n 100 --out output/bridge_analysis

Output: results.json and fig_bridge_analysis.png.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "fe_coupling")]


def scores(Z, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import silhouette_score
    from sklearn.model_selection import cross_val_score
    acc = cross_val_score(LogisticRegression(max_iter=1000), Z, y, cv=5).mean()
    return {"cv_accuracy": float(acc), "silhouette": float(silhouette_score(Z, y))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100, help="samples per group")
    ap.add_argument("--browser-n", type=int, default=10, help="samples per group in the browser-size subset")
    ap.add_argument("--side", type=int, default=64)
    ap.add_argument("--out", default=str(ROOT / "output" / "bridge_analysis"))
    ap.add_argument("--plot-only", action="store_true", help="redraw Fig. 14 from fig14_data.npz")
    a = ap.parse_args(argv)
    from trabecular import bridge as B, datasets as D
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.plot_only:
        figure(out)
        return
    res = {"n_per_group": a.n, "side": a.side, "seconds": {}}

    t = time.perf_counter()
    spec = D.DatasetSpec(groups=[D.Group("low_bvtv", a.n, (0.20, 0.28), (140, 180)),
                                 D.Group("high_bvtv", a.n, (0.36, 0.45), (190, 230))],
                         shape_zyx=(a.side,) * 3, seed=3)
    S = D.generate_dataset(spec, measure=True)
    res["seconds"]["generate_and_measure"] = round(time.perf_counter() - t, 1)
    res["seconds"]["per_sample"] = round(res["seconds"]["generate_and_measure"] / len(S), 2)
    y = np.array([0 if s["group"] == "low_bvtv" else 1 for s in S])
    Xm = np.array([[s["morphometrics"][k] for k in B.MORPH_FEATURES] for s in S])
    Xi = np.stack([B.image_features(s["mask"], 12) for s in S])
    sub = np.r_[np.where(y == 0)[0][:a.browser_n], np.where(y == 1)[0][:a.browser_n]]

    emb = {}
    res["reduction"] = []
    for fname, X in (("morphometrics", Xm), ("image", Xi)):
        for method in ("pca", "umap"):
            for label, idx in (("browser", sub), ("script", np.arange(len(S)))):
                t = time.perf_counter()
                Z, info = B.reduce(X[idx], method, 2, seed=0)
                secs = time.perf_counter() - t
                r = {"features": fname, "method": method, "size": label, "n": int(len(idx)),
                     "seconds": round(secs, 2), **scores(Z, y[idx])}
                if method == "pca":
                    r["explained_variance_2"] = float(sum(info["explained_variance_ratio"]))
                res["reduction"].append(r)
                if label == "script":
                    emb[(fname, method)] = Z
                print(r, flush=True)

    # mechanical data: strain cubes from one FE solution
    t = time.perf_counter()
    from trabecular.fe.coupling import generate_bone_volume, run_fe_analysis
    from trabecular.fe.common import strain_to_voxels
    vol = generate_bone_volume(nx=96, ny=96, nz=64, target_bvtv=0.35, seed=11, close_iters=1,
                               aniso_ratio=2.0, perforation=0.15, verbose=False, measure=False)
    m = np.asarray(vol["bone_mask"]).astype(np.uint8)
    fe = run_fe_analysis(m, 0.039, load_type="compression", applied_strain=0.01, verbose=False)
    sv = strain_to_voxels(fe["strain_field"], m.shape, 0.039, "eps_von_mises").astype(np.float32)
    cubes = B.cut_cubes(sv, 16)
    mcubes = B.cut_cubes(m, 16)
    Xs = np.stack([B.image_features(c, 8) for _, c in cubes])
    bv = np.array([c.mean() for _, c in mcubes])
    Zs, infos = B.reduce(Xs, "pca", 2)
    Zu, _ = B.reduce(Xs, "umap", 2, seed=0)
    res["strain_maps"] = {"cubes": len(cubes), "explained_variance_2": float(sum(infos["explained_variance_ratio"])),
                          "corr_pc1_bvtv": float(abs(np.corrcoef(Zs[:, 0], bv)[0, 1])),
                          "E_app_MPa": float(fe["apparent_modulus"])}
    res["seconds"]["strain_maps"] = round(time.perf_counter() - t, 1)

    # going back
    curve = B.reconstruction_curve(Xi, ks=(1, 2, 4, 8, 16, 32, 64))
    res["reconstruction_error_image"] = {str(k): v for k, v in curve.items()}
    (out / "results.json").write_text(json.dumps(res, indent=1))

    # one cube and its reconstruction from 2, 8 and 32 components, for panel (d)
    i0 = 0
    slices = [Xi[i0].reshape(12, 12, 12)[:, 6, :]]
    for k in (2, 8, 32):
        Z, info = B.reduce(Xi, "pca", k)
        slices.append(B.inverse_pca(Z[i0], info)[0].reshape(12, 12, 12)[:, 6, :])
    # everything the figure needs, so that it can be redrawn without the hour-long generation
    np.savez_compressed(out / "fig14_data.npz", y=y, Zs=Zs, Zu=Zu, bv=bv, slices=np.stack(slices),
                        curve_k=np.array(list(curve)), curve_v=np.array(list(curve.values())),
                        **{f"emb_{f}_{m}": Z for (f, m), Z in emb.items()})
    figure(out)
    print(json.dumps(res, indent=1))


def figure(out: Path):
    """Fig. 14, drawn from results.json and fig14_data.npz."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paper_style import BLUE, ORANGE, apply, panel
    apply()
    res = json.loads((out / "results.json").read_text())
    d = np.load(out / "fig14_data.npz")
    y = d["y"]
    fig, ax = plt.subplots(2, 4, figsize=(18, 8.8))
    for j, (f, m) in enumerate([("morphometrics", "pca"), ("morphometrics", "umap"), ("image", "pca"), ("image", "umap")]):
        Z = d[f"emb_{f}_{m}"]
        for g, col, lab in ((0, BLUE, "low BV/TV"), (1, ORANGE, "high BV/TV")):
            ax[0, j].scatter(Z[y == g, 0], Z[y == g, 1], color=col, s=10, label=lab)
        r = next(x for x in res["reduction"] if x["features"] == f and x["method"] == m and x["size"] == "script")
        acc = r["cv_accuracy"]
        acc_s = f"{acc:.2f}" if round(acc, 2) == acc else f"{acc:.3f}"
        ax[0, j].set_title(f"{f}, {m.upper()}\naccuracy {acc_s}, silhouette {r['silhouette']:.2f}")
        ax[0, j].set_xlabel("component 1")
        ax[0, j].set_ylabel("component 2")
    ax[0, 0].legend(loc="best", markerscale=1.5)
    sc = ax[1, 0].scatter(d["Zs"][:, 0], d["Zs"][:, 1], c=d["bv"], cmap="viridis", s=12)
    fig.colorbar(sc, ax=ax[1, 0], label="cube BV/TV")
    ax[1, 0].set_title("strain-map cubes, PCA")
    ax[1, 1].scatter(d["Zu"][:, 0], d["Zu"][:, 1], c=d["bv"], cmap="viridis", s=12)
    ax[1, 1].set_title("strain-map cubes, UMAP")
    for a_ in ax[1, :2]:
        a_.set_xlabel("component 1")
        a_.set_ylabel("component 2")
    ax[1, 2].plot(d["curve_k"], d["curve_v"] * 100, "o-", color=BLUE)
    ax[1, 2].set_xscale("log", base=2)
    ax[1, 2].set_xlabel("PCA components kept")
    ax[1, 2].set_ylabel("reconstruction error (%)")
    ax[1, 2].set_title("going back from image features")
    # (d): the original slice and three reconstructions as a 2 x 2 grid of readable images
    ax[1, 3].axis("off")
    for n, (img, t) in enumerate(zip(d["slices"], ("original", "2 components", "8 components", "32 components"))):
        sub = ax[1, 3].inset_axes([0.02 + 0.5 * (n % 2), 0.52 - 0.52 * (n // 2), 0.44, 0.40])
        sub.imshow(img, cmap="gray", origin="lower", vmin=0, vmax=1, interpolation="nearest")
        sub.set_xticks([]); sub.set_yticks([])
        sub.set_title(t, fontsize=10)
    for a_, l in ((ax[0, 0], "a"), (ax[1, 0], "b"), (ax[1, 2], "c"), (ax[1, 3], "d")):   # as in the caption
        panel(a_, l, x=-0.14)
    fig.tight_layout(w_pad=2, h_pad=2.5)
    fig.savefig(out / "fig_bridge_analysis.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
