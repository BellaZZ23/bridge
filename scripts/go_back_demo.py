"""
Go back from reduced data to the sample (the reverse step of the quantum bridge).

Generates two groups of synthetic cubes (low and high BV/TV), reduces them by
PCA and goes back:
  * image features (each cube resampled to 16^3): one slice of a cube, the same
    slice rebuilt from a few components, and the error against the number kept;
  * morphometrics: original against rebuilt values for one sample;
  * the nearest stored sample, the way back for UMAP or t-SNE.

    python scripts/go_back_demo.py                 # 10 + 10 cubes of 48^3, about 2 min
    python scripts/go_back_demo.py --n 20 --size 64 --out output/go_back

Writes go_back.png and go_back.csv to --out.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from trabecular import bridge as B            # noqa: E402
from trabecular import datasets as D          # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=10, help="samples per group")
    ap.add_argument("--size", type=int, default=48, help="cube size in voxels")
    ap.add_argument("--k", type=int, default=2, help="components kept for the morphometric example")
    ap.add_argument("--sample", type=int, default=0, help="index of the sample to show")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "output" / "go_back"))
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    spec = D.DatasetSpec(groups=[D.Group("low_bvtv", a.n, (0.20, 0.28), (140, 180)),
                                 D.Group("high_bvtv", a.n, (0.36, 0.45), (190, 230))],
                         shape_zyx=(a.size,) * 3, seed=a.seed)
    print(f"generating and measuring {2 * a.n} cubes of {a.size}^3 ...", flush=True)
    samples = D.generate_dataset(spec, measure=True,
                                 progress=lambda i, n: print(f"  {i}/{n}", end="\r", flush=True))
    print()
    i = a.sample

    # 1. image features: go back from k components to a 16^3 image
    X_img = np.stack([B.image_features(s["mask"], 16) for s in samples])
    kmax = X_img.shape[0] - 1
    ks = [k for k in (2, 8, 32) if k <= kmax] or [kmax]
    rebuilt = {}
    for k in ks:
        Z, info = B.reduce(X_img, "pca", k)
        rebuilt[k] = B.inverse_pca(Z[i], info)[0].reshape(16, 16, 16)
    curve = B.reconstruction_curve(X_img, ks=[1, 2, 4, 8, 16, 32])

    # 2. morphometrics: go back from k components to the measures
    names = list(B.MORPH_FEATURES)
    X_m = np.array([[s["morphometrics"][f] for f in names] for s in samples])
    Zm, info_m = B.reduce(X_m, "pca", a.k)
    xr = B.inverse_pca(Zm[i], info_m)[0]
    sd = X_m.std(axis=0, ddof=0); sd[sd == 0] = 1
    err_sd = np.abs(xr - X_m[i]) / sd
    print(f"\nSample {D.sample_id(samples[i])}: morphometrics rebuilt from {a.k} PCA components "
          f"({sum(info_m['explained_variance_ratio']) * 100:.0f}% of the variance)")
    print(f"{'measure':22s} {'original':>10s} {'rebuilt':>10s} {'error (SD)':>11s}")
    rows = []
    for f, x0, x1, e in zip(names, X_m[i], xr, err_sd):
        print(f"{B.MORPH_LABELS.get(f, f):22s} {x0:10.4g} {x1:10.4g} {e:11.2f}")
        rows.append((f, x0, x1, e))
    print(f"mean error {err_sd.mean():.2f} SD per measure")

    # 3. nearest stored sample (the way back for UMAP / t-SNE)
    others = np.delete(Zm, i, axis=0)
    j = B.nearest_sample(others, Zm[i]); j += j >= i
    print(f"nearest other sample in reduced space: {D.sample_id(samples[j])}")

    import csv
    with open(out / "go_back.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["measure", "original", "rebuilt", "error_sd"]); w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    orig = X_img[i].reshape(16, 16, 16)
    fig, ax = plt.subplots(1, len(ks) + 2, figsize=(3 * (len(ks) + 2), 3.2))
    vmin, vmax = float(orig.min()), float(orig.max())
    ax[0].imshow(orig[:, 8, :], cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
    ax[0].set_title("Original (16³ features)")
    for a_, k in zip(ax[1:], ks):
        a_.imshow(rebuilt[k][:, 8, :], cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
        a_.set_title(f"Rebuilt from {k} components")
    for a_ in ax[:-1]:
        a_.axis("off")
    ax[-1].plot(list(curve), [v * 100 for v in curve.values()], "o-", color="#1D5C8C")
    ax[-1].set_xscale("log", base=2)
    ax[-1].set_xlabel("components kept"); ax[-1].set_ylabel("reconstruction error (%)")
    fig.suptitle(f"Going back from PCA components to the image ({D.sample_id(samples[i])})")
    fig.tight_layout()
    fig.savefig(out / "go_back.png", dpi=150)
    print(f"\nsaved {out / 'go_back.png'} and {out / 'go_back.csv'}")


if __name__ == "__main__":
    main()
