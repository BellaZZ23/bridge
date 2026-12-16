"""
Is UMAP fit for the quantum bridge? Three checks on morphometric features of
two groups of synthetic cubes (low and high BV/TV, as in bridge_analysis.py):

  a. Stability: UMAP with 10 random seeds; group separation (cross-validated
     accuracy, silhouette), trustworthiness, and Procrustes disparity between
     embeddings (0 = same shape).
  b. New samples and going back (5-fold): fit on 4/5, place the held-out 1/5
     (PCA: exact transform; UMAP: transform with the saved model), classify
     them, and recover their features (PCA: inverse; UMAP: inverse_transform;
     or the nearest stored sample). Errors per feature in units of its SD.
  c. Kernel concentration: the fidelity kernel of the bridge's angle encoding,
     k(x, x') = prod_j cos^2((theta_j - theta'_j) / 2), for PCA and UMAP with
     2, 4 and 8 components (qubits) and for all 10 features; off-diagonal
     mean and spread, and accuracy of an SVM on the kernel.

    python scripts/umap_analysis.py --n 100 --out output/umap_analysis

Features are cached in features.npz. Output: results.json, fig_umap_analysis.png.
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


def features(n, side, out):
    from trabecular import bridge as B, datasets as D
    f = out / "features.npz"
    if f.exists():
        z = np.load(f)
        return z["X"], z["y"]
    spec = D.DatasetSpec(groups=[D.Group("low_bvtv", n, (0.20, 0.28), (140, 180)),
                                 D.Group("high_bvtv", n, (0.36, 0.45), (190, 230))],
                         shape_zyx=(side,) * 3, seed=3)
    S = D.generate_dataset(spec, measure=True)
    y = np.array([0 if s["group"] == "low_bvtv" else 1 for s in S])
    X = np.array([[s["morphometrics"][k] for k in B.MORPH_FEATURES] for s in S], float)
    np.savez(f, X=X, y=y)
    return X, y


def angle_kernel(E1, E2):
    d = E1[:, None, :] - E2[None, :, :]
    return np.prod(np.cos(d / 2) ** 2, axis=2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--side", type=int, default=64)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "output" / "umap_analysis"))
    a = ap.parse_args(argv)
    from scipy.spatial import procrustes
    from sklearn.linear_model import LogisticRegression
    from sklearn.manifold import trustworthiness
    from sklearn.metrics import silhouette_score
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.svm import SVC
    from trabecular import bridge as B
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    X, y = features(a.n, a.side, out)
    Xs, mean, sd = B.standardise(X)
    res = {"n_samples": int(len(y)), "features": list(B.MORPH_FEATURES), "seconds_features": round(time.perf_counter() - t0, 1)}

    # a. stability
    acc = lambda Z: float(cross_val_score(LogisticRegression(max_iter=1000), Z, y, cv=5).mean())
    Zp, _ = B.reduce(X, "pca", 2)
    emb = [B.reduce(X, "umap", 2, seed=s)[0] for s in range(a.seeds)]
    res["stability"] = {
        "pca": {"accuracy": acc(Zp), "silhouette": float(silhouette_score(Zp, y)),
                "trustworthiness": float(trustworthiness(Xs, Zp, n_neighbors=10))},
        "umap": {"accuracy": [acc(Z) for Z in emb], "silhouette": [float(silhouette_score(Z, y)) for Z in emb],
                 "trustworthiness": [float(trustworthiness(Xs, Z, n_neighbors=10)) for Z in emb],
                 "procrustes_vs_seed0": [float(procrustes(emb[0], Z)[2]) for Z in emb[1:]]}}
    print("stability", json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else v)
                                   for k, v in res["stability"]["umap"].items()}), flush=True)

    # b. held-out placement and inverse
    errs = {k: [] for k in ("pca_inverse", "umap_inverse", "umap_nearest", "pca_nearest", "train_mean")}
    accs = {"pca": [], "umap": []}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        Zp_tr, ip = B.reduce(X[tr], "pca", 2)
        Zu_tr, iu = B.reduce(X[tr], "umap", 2, seed=0)
        Zp_te, Zu_te = B.apply_pca(X[te], ip), B.apply_umap(X[te], iu)
        for k, (Ztr, Zte) in (("pca", (Zp_tr, Zp_te)), ("umap", (Zu_tr, Zu_te))):
            clf = LogisticRegression(max_iter=1000).fit(Ztr, y[tr])
            accs[k].append(float(clf.score(Zte, y[te])))
        rec = {"pca_inverse": B.inverse_pca(Zp_te, ip), "umap_inverse": B.inverse_umap(Zu_te, iu),
               "umap_nearest": X[tr][[B.nearest_sample(Zu_tr, z) for z in Zu_te]],
               "pca_nearest": X[tr][[B.nearest_sample(Zp_tr, z) for z in Zp_te]],
               "train_mean": np.repeat(X[tr].mean(axis=0, keepdims=True), len(te), axis=0)}
        for k, R in rec.items():
            errs[k].append(np.abs(R - X[te]) / sd)
    res["held_out"] = {"accuracy": {k: float(np.mean(v)) for k, v in accs.items()},
                       "error_per_feature_sd": {k: np.vstack(v).mean(axis=0).tolist() for k, v in errs.items()},
                       "error_mean_sd": {k: float(np.vstack(v).mean()) for k, v in errs.items()},
                       "error_units": {k: {f: float((np.vstack(v)[:, j] * sd[j]).mean())
                                           for j, f in enumerate(B.MORPH_FEATURES) if f in ("BVTV", "TbTh_um", "ConnD_per_mm3", "DA")}
                                       for k, v in errs.items()}}
    print("held_out", json.dumps(res["held_out"]["error_mean_sd"]), res["held_out"]["accuracy"], flush=True)

    # c. kernel concentration of the angle encoding
    res["kernel"] = []
    cases = [("pca", k) for k in (2, 4, 8)] + [("umap", k) for k in (2, 4, 8)] + [("all features", 10)]
    for method, k in cases:
        Z = Xs if method == "all features" else B.reduce(X, method, k, seed=0)[0]
        E, _ = B.encode(Z, "angle")
        K = angle_kernel(E, E)
        off = K[~np.eye(len(K), dtype=bool)]
        svm = float(cross_val_score(SVC(kernel="precomputed"), K, y, cv=StratifiedKFold(5, shuffle=True, random_state=0)).mean()) \
            if True else None
        # cross_val_score with a precomputed kernel slices rows and columns correctly in scikit-learn
        res["kernel"].append({"reduction": method, "qubits": int(E.shape[1]), "offdiag_mean": float(off.mean()),
                              "offdiag_sd": float(off.std()), "offdiag_median": float(np.median(off)),
                              "svm_accuracy": svm})
        print(res["kernel"][-1], flush=True)
    res["seconds_total"] = round(time.perf_counter() - t0, 1)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    figure(res, out / "fig_umap_analysis.png")
    print("written to", out)


def figure(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from trabecular.bridge import MORPH_LABELS
    BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#8a8a85"
    plt.rcParams.update({"font.size": 11})
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1, 1.7, 1]})
    st = res["stability"]
    for j, (key, lab) in enumerate((("accuracy", "accuracy"), ("silhouette", "silhouette"), ("trustworthiness", "trustworth."))):
        v = st["umap"][key]
        ax[0].scatter(np.full(len(v), j) + np.linspace(-0.12, 0.12, len(v)), v, color=ORANGE, s=18, label="UMAP, 10 seeds" if j == 0 else None)
        ax[0].scatter([j], [st["pca"][key]], color=BLUE, marker="D", s=40, label="PCA" if j == 0 else None)
    ax[0].set_xticks([0, 1, 2]); ax[0].set_xticklabels(["accuracy", "silhouette", "trustworthiness"])
    ax[0].set_ylim(0, 1.05); ax[0].legend(frameon=False, loc="lower left")
    ax[0].set_title("stability over ten seeds", loc="left")
    ho = res["held_out"]["error_per_feature_sd"]
    names = [MORPH_LABELS.get(f, f) for f in res["features"]]
    xs = np.arange(len(names)); w = 0.2
    for i, (k, col, lab) in enumerate((("pca_inverse", BLUE, "PCA inverse"), ("umap_inverse", ORANGE, "UMAP inverse"),
                                       ("umap_nearest", "#f3a77f", "UMAP nearest sample"), ("train_mean", GREY, "training mean"))):
        ax[1].bar(xs + (i - 1.5) * w, ho[k], w, color=col, label=lab)
    ax[1].set_xticks(xs); ax[1].set_xticklabels(names, rotation=45, ha="right")
    ax[1].set_ylabel("error of held-out samples (SD)"); ax[1].set_ylim(0, 1.15); ax[1].legend(frameon=False, ncol=4, loc="upper center", fontsize=9.5, columnspacing=1.0)
    ax[1].set_title("going back from two components", loc="left")
    kr = res["kernel"]
    for method, col in (("pca", BLUE), ("umap", ORANGE)):
        r = [q for q in kr if q["reduction"] == method]
        ax[2].errorbar([q["qubits"] for q in r], [q["offdiag_mean"] for q in r], yerr=[q["offdiag_sd"] for q in r],
                       color=col, marker="o", lw=2, capsize=3, label=method.upper())
    allf = [q for q in kr if q["reduction"] == "all features"][0]
    ax[2].errorbar([allf["qubits"]], [allf["offdiag_mean"]], yerr=[allf["offdiag_sd"]], color=GREY, marker="s", capsize=3, label="all 10 features")
    ax[2].set_xlabel("qubits (components)"); ax[2].set_ylabel("off-diagonal kernel value (mean ± SD)")
    ax[2].set_ylim(0, 1); ax[2].legend(frameon=False)
    ax[2].set_title("angle-encoding kernel", loc="left")
    for a_, l in zip(ax, "abc"):
        a_.text(-0.02, 1.1, f"({l})", transform=a_.transAxes, fontweight="bold", ha="right")
        for s in ("top", "right"):
            a_.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=300)


if __name__ == "__main__":
    main()
