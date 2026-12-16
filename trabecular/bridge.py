"""
trabecular.bridge
=================
The quantum bridge: from volumes to a small set of numbers a quantum model
can load.

A quantum circuit can take only a few numbers per sample (one rotation angle
per qubit, or 2^n amplitudes on n qubits), while a micro-CT cube or a strain
map has hundreds of thousands of voxels. The bridge closes that gap in three
steps:

1. **Features.** Each sample becomes a vector: its morphometrics (BV/TV,
   Tb.Th, Tb.Sp, Tb.N, BS/BV, Conn.D, SMI, DA, correlation lengths) or its
   image (the volume or strain map block-averaged to a small grid; a strain
   map is treated like a greyscale image).
2. **Reduction.** The vectors are standardised and reduced to a few
   components: PCA (linear; the components can be applied to new samples),
   UMAP or t-SNE (non-linear; need ``umap-learn`` / ``scikit-learn``).
3. **Encoding.** The components are scaled for a circuit: angle encoding
   (one component per qubit, scaled to [0, pi]) or amplitude encoding (the
   vector padded to a power of two and normalised; log2 of its length
   qubits).

``bridge_bundle`` writes the result as a ZIP with the features, the reduced
and encoded data, the labels, a manifest holding everything needed to apply
the same transform to new samples, and loader examples for Qiskit and
PennyLane (as text; neither is a dependency).

No Streamlit imports.
"""
from __future__ import annotations

import csv
import io
import json
import math
import warnings
import zipfile
from datetime import datetime, timezone

import numpy as np

MORPH_FEATURES = ("BVTV", "TbTh_um", "TbSp_um", "TbN_per_mm", "BSBV_per_mm",
                  "ConnD_per_mm3", "SMI", "DA", "corr_len_xy_um", "corr_len_z_um")
MORPH_LABELS = {"BVTV": "BV/TV", "TbTh_um": "Tb.Th (µm)", "TbSp_um": "Tb.Sp (µm)",
                "TbN_per_mm": "Tb.N (1/mm)", "BSBV_per_mm": "BS/BV (1/mm)",
                "ConnD_per_mm3": "Conn.D (1/mm³)", "SMI": "SMI", "DA": "DA",
                "corr_len_xy_um": "Corr. length XY (µm)", "corr_len_z_um": "Corr. length Z (µm)"}


# ── 1. Features ──────────────────────────────────────────────────────────────

def morphometric_features(mask, voxel_um: float) -> dict:
    """Architecture measures of one binary cube (no FE)."""
    from trabecular.generator_comparison import measure
    m = np.asarray(mask).astype(bool)
    r = measure(m, float(voxel_um), fe=False, r_max=min(40, max(4, min(m.shape) // 2 - 1)))
    return {k: float(r[k]) for k in MORPH_FEATURES if k in r and np.isscalar(r[k])}


def image_features(volume, size: int = 16) -> np.ndarray:
    """Volume resampled to size³ by area averaging, flattened (float32)."""
    from scipy.ndimage import zoom
    v = np.asarray(volume, np.float32)
    if v.ndim != 3:
        raise ValueError("image features need a 3-D volume")
    small = zoom(v, [size / n for n in v.shape], order=1, prefilter=False)
    return small.astype(np.float32).ravel()


def cut_cubes(volume, cube: int, max_cubes: int = 200, min_fraction: float | None = None):
    """Non-overlapping cubes of side ``cube`` from a volume, in raster order.

    ``min_fraction`` (for masks) drops cubes with less than that fraction of
    non-zero voxels, such as cubes outside the specimen. Returns a list of
    (origin (z, y, x), cube array).
    """
    v = np.asarray(volume)
    out = []
    for z in range(0, v.shape[0] - cube + 1, cube):
        for y in range(0, v.shape[1] - cube + 1, cube):
            for x in range(0, v.shape[2] - cube + 1, cube):
                c = v[z:z + cube, y:y + cube, x:x + cube]
                if min_fraction is not None and (c != 0).mean() < min_fraction:
                    continue
                out.append(((z, y, x), c))
                if len(out) >= max_cubes:
                    return out
    return out


# ── 2. Reduction ─────────────────────────────────────────────────────────────

def available_reducers() -> dict:
    out = {"pca": "PCA (linear)"}
    try:
        import umap  # noqa: F401
        out["umap"] = "UMAP (non-linear)"
    except Exception:
        pass
    try:
        import sklearn  # noqa: F401
        out["tsne"] = "t-SNE (non-linear, 2-3 components)"
    except Exception:
        pass
    return out


def standardise(X):
    X = np.asarray(X, float)
    mean = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return (X - mean) / sd, mean, sd


def reduce(X, method: str = "pca", n_components: int = 4, seed: int = 0) -> tuple:
    """Standardise X (samples x features) and reduce it.

    Returns (Z, info). For PCA ``info`` holds the mean, scale, components and
    explained variance, which is all a new sample needs:
    z = ((x - mean) / scale) @ components.T.
    """
    X = np.asarray(X, float)
    n, d = X.shape
    if n < 2:
        raise ValueError("Reduction needs at least two samples.")
    k = int(max(1, min(n_components, d, n - 1 if method == "pca" else n)))
    Xs, mean, scale = standardise(X)
    info = {"method": method, "n_components": k, "n_samples": n, "n_features": d,
            "mean": mean.tolist(), "scale": scale.tolist()}
    if method == "pca":
        U, S, Vt = np.linalg.svd(Xs, full_matrices=False)
        comps = Vt[:k]
        # fix the sign so the largest loading of each component is positive
        sign = np.sign(comps[np.arange(k), np.abs(comps).argmax(axis=1)])
        comps = comps * sign[:, None]
        Z = Xs @ comps.T
        var = S ** 2 / max(1, n - 1)
        info.update({"components": comps.tolist(),
                     "explained_variance_ratio": (var[:k] / var.sum()).tolist() if var.sum() else [0.0] * k,
                     "explained_variance_ratio_all": (var / var.sum()).tolist() if var.sum() else []})
        return Z, info
    if method == "umap":
        import umap
        nn = int(max(2, min(15, n - 1)))
        model = umap.UMAP(n_components=k, n_neighbors=nn, random_state=seed)
        Z = model.fit_transform(Xs)
        # the fitted model places new samples (transform) and goes back
        # (inverse_transform); it is kept out of the JSON manifest ("_" key)
        # and saved beside it by bridge_bundle
        info.update({"n_neighbors": nn, "seed": int(seed), "_model": model})
        return np.asarray(Z, float), info
    if method == "tsne":
        from sklearn.manifold import TSNE
        k = min(k, 3)
        perp = float(max(2.0, min(30.0, (n - 1) / 3.0)))
        Z = TSNE(n_components=k, perplexity=perp, random_state=seed, init="pca").fit_transform(Xs)
        info.update({"n_components": k, "perplexity": perp})
        return np.asarray(Z, float), info
    raise ValueError(f"unknown reducer {method!r}")


def apply_umap(X, info: dict, model=None) -> np.ndarray:
    """Place new samples (rows of X, raw features) in a fitted UMAP embedding.

    Uses the stored standardisation and the fitted model (``info["_model"]``,
    or ``model`` loaded from the export with :func:`load_umap_model`).
    The placement is approximate: UMAP embeds new points by their nearest
    neighbours in the training set.
    """
    model = model if model is not None else info.get("_model")
    if model is None:
        raise ValueError("no fitted UMAP model: pass model= or use the info from reduce()")
    Xs = (np.atleast_2d(np.asarray(X, float)) - np.asarray(info["mean"])) / np.asarray(info["scale"])
    return np.asarray(model.transform(Xs), float)


def _inside_embedding(Z: np.ndarray, model) -> np.ndarray:
    """True for points inside the triangulation that umap-learn inverts with."""
    from scipy.spatial import Delaunay
    tri = Delaunay(model.embedding_, incremental=True, qhull_options="QJ")
    return tri.find_simplex(np.asarray(Z, np.float32)) >= 0


def inverse_umap(Z, info: dict, model=None) -> np.ndarray:
    """Approximate features for points of a UMAP embedding (inverse_transform).

    Works for points inside the region covered by the training samples (their
    convex hull in the embedding); the result is an interpolation between nearby
    training samples, not an exact inverse. Outside that region umap-learn has no
    triangle to start from and can return features of the wrong group, so a
    RuntimeWarning is given: use :func:`nearest_sample` there.
    """
    model = model if model is not None else info.get("_model")
    if model is None:
        raise ValueError("no fitted UMAP model: pass model= or use the info from reduce()")
    Z = np.atleast_2d(np.asarray(Z, float))
    n_out = int((~_inside_embedding(Z, model)).sum())
    if n_out:
        warnings.warn(f"{n_out} of {len(Z)} points lie outside the region covered by the training "
                      "samples, where the UMAP inverse is unreliable; use nearest_sample instead.",
                      RuntimeWarning, stacklevel=2)
    Xs = np.asarray(model.inverse_transform(Z), float)
    return Xs * np.asarray(info["scale"]) + np.asarray(info["mean"])


def public_info(info: dict) -> dict:
    """The JSON-safe part of a reduction ``info`` (drops "_" keys such as the model)."""
    return {k: v for k, v in info.items() if not str(k).startswith("_")}


def model_bytes(info: dict) -> bytes | None:
    """The fitted UMAP model as joblib bytes, or None."""
    model = info.get("_model")
    if model is None:
        return None
    import joblib
    b = io.BytesIO()
    joblib.dump(model, b)
    return b.getvalue()


def load_umap_model(path_or_bytes):
    """Load a UMAP model saved by :func:`bridge_bundle` (umap_model.joblib)."""
    import joblib
    if isinstance(path_or_bytes, (bytes, bytearray)):
        return joblib.load(io.BytesIO(path_or_bytes))
    return joblib.load(path_or_bytes)


def apply_pca(X, info: dict) -> np.ndarray:
    """Apply a fitted PCA (from ``reduce``) to new samples."""
    X = np.atleast_2d(np.asarray(X, float))
    return ((X - np.asarray(info["mean"])) / np.asarray(info["scale"])) @ np.asarray(info["components"]).T


def inverse_pca(Z, info: dict) -> np.ndarray:
    """Back from PCA components to features: x = scale * (z W) + mean.

    Exact up to the components that were discarded. With image features the
    result reshapes to a (low-resolution) volume; see reconstruction_curve.
    """
    Z = np.atleast_2d(np.asarray(Z, float))
    W = np.asarray(info["components"])
    return (Z @ W) * np.asarray(info["scale"]) + np.asarray(info["mean"])


def reconstruction_curve(X, ks=None) -> dict:
    """Relative reconstruction error of X (samples x features) against the
    number of PCA components kept: ||X - X_k|| / ||X - mean||."""
    X = np.asarray(X, float)
    kmax = int(min(X.shape[0] - 1, X.shape[1]))
    ks = [k for k in (ks or (1, 2, 4, 8, 16, 32)) if 1 <= k <= kmax] or [kmax]
    centred = X - X.mean(axis=0)
    denom = float(np.linalg.norm(centred)) or 1.0
    out = {}
    for k in ks:
        Z, info = reduce(X, "pca", k)
        out[k] = float(np.linalg.norm(X - inverse_pca(Z, info)) / denom)
    return out


def nearest_sample(Z, z) -> int:
    """Index of the stored sample closest to a point z in reduced space.
    For non-linear reductions (UMAP, t-SNE), which have no exact inverse,
    this recovers the original volume behind any reduced point."""
    Z = np.asarray(Z, float)
    return int(np.argmin(np.sum((Z - np.asarray(z, float)) ** 2, axis=1)))


# ── 3. Encoding ──────────────────────────────────────────────────────────────

ENCODINGS = {
    "angle": "Angle encoding (one component per qubit, scaled to 0-π)",
    "amplitude": "Amplitude encoding (unit vector of length 2^n on n qubits)",
}


def encode(Z, scheme: str = "angle") -> tuple:
    """Scale reduced features for a circuit. Returns (E, info)."""
    Z = np.asarray(Z, float)
    if scheme == "angle":
        lo, hi = Z.min(axis=0), Z.max(axis=0)
        span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
        E = (Z - lo) / span * np.pi
        return E, {"scheme": "angle", "qubits": int(Z.shape[1]), "min": lo.tolist(),
                   "max": hi.tolist(), "range": [0.0, math.pi],
                   "note": "angle_i = pi * (z_i - min_i) / (max_i - min_i); use as RY(angle_i) on qubit i"}
    if scheme == "amplitude":
        d = Z.shape[1]
        q = max(1, int(math.ceil(math.log2(max(d, 2)))))
        P = np.zeros((Z.shape[0], 2 ** q))
        P[:, :d] = Z
        norm = np.linalg.norm(P, axis=1, keepdims=True)
        P = np.where(norm > 1e-12, P / np.where(norm > 1e-12, norm, 1.0), 2 ** (-q / 2))
        return P, {"scheme": "amplitude", "qubits": q, "length": 2 ** q, "padded_from": d,
                   "note": "each row is a unit vector; pass it to an amplitude-embedding / initialize gate"}
    raise ValueError(f"unknown encoding {scheme!r}")


def qubit_estimate(n_components: int, scheme: str) -> int:
    if scheme == "angle":
        return int(n_components)
    return max(1, int(math.ceil(math.log2(max(int(n_components), 2)))))


# ── 4. Export ────────────────────────────────────────────────────────────────

LOADER_QISKIT = '''# Load the encoded features into Qiskit circuits (example; needs qiskit)
import numpy as np, json
from qiskit import QuantumCircuit

manifest = json.load(open("manifest.json"))
E = np.load("encoded.npy")
labels = np.loadtxt("labels.csv", delimiter=",", skiprows=1, usecols=1, dtype=str)

def circuit(row):
    if manifest["encoding"]["scheme"] == "angle":
        qc = QuantumCircuit(len(row))
        for i, a in enumerate(row):
            qc.ry(float(a), i)
    else:
        qc = QuantumCircuit(manifest["encoding"]["qubits"])
        qc.initialize(row, qc.qubits)
    return qc

circuits = [circuit(r) for r in E]
'''

LOADER_PENNYLANE = '''# Load the encoded features with PennyLane (example; needs pennylane)
import numpy as np, json
import pennylane as qml

manifest = json.load(open("manifest.json"))
E = np.load("encoded.npy")
n = manifest["encoding"]["qubits"]
dev = qml.device("default.qubit", wires=n)

@qml.qnode(dev)
def embed(row):
    if manifest["encoding"]["scheme"] == "angle":
        qml.AngleEmbedding(row, wires=range(n), rotation="Y")
    else:
        qml.AmplitudeEmbedding(row, wires=range(n), normalize=True)
    return qml.state()
'''


def _csv(header, rows) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    for r in rows:
        w.writerow(["%.8g" % x if isinstance(x, (float, np.floating)) else x for x in r])
    return buf.getvalue().encode()


def bridge_bundle(sample_ids, labels, X, feature_names, Z, red_info, E, enc_info,
                  meta: dict | None = None, app_version: str = "unknown") -> bytes:
    """ZIP of a reduced, encoded dataset (see module docstring)."""
    X, Z, E = np.asarray(X, float), np.asarray(Z, float), np.asarray(E, float)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "app_version": app_version, "n_samples": int(X.shape[0]),
        "features": list(feature_names), "reduction": public_info(red_info), "encoding": enc_info,
        "dataset": meta or {},
        "files": {
            "features.csv": "standardisation input: one row per sample, one column per feature",
            "reduced.csv / reduced.npy": "the reduced components",
            "encoded.npy / encoded.csv": "components scaled for the circuit (see encoding)",
            "labels.csv": "sample id and group (class) of each row",
            "loader_qiskit.py, loader_pennylane.py": "examples of loading encoded.npy",
        },
    }
    mb = model_bytes(red_info)
    if mb is not None:
        manifest["files"]["umap_model.joblib"] = ("fitted UMAP model: trabecular.bridge.load_umap_model, then "
                                                  "apply_umap / inverse_umap with this manifest's reduction")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        ids = list(sample_ids)
        zf.writestr("features.csv", _csv(["sample"] + list(feature_names),
                                         [[i] + list(r) for i, r in zip(ids, X)]))
        zf.writestr("reduced.csv", _csv(["sample"] + [f"c{j + 1}" for j in range(Z.shape[1])],
                                        [[i] + list(r) for i, r in zip(ids, Z)]))
        zf.writestr("encoded.csv", _csv(["sample"] + [f"q{j}" for j in range(E.shape[1])],
                                        [[i] + list(r) for i, r in zip(ids, E)]))
        for name, arr in (("reduced.npy", Z), ("encoded.npy", E)):
            b = io.BytesIO()
            np.save(b, arr.astype(np.float64))
            zf.writestr(name, b.getvalue())
        zf.writestr("labels.csv", _csv(["sample", "group"], zip(ids, labels)))
        zf.writestr("manifest.json", json.dumps(manifest, indent=1, default=float))
        zf.writestr("loader_qiskit.py", LOADER_QISKIT)
        zf.writestr("loader_pennylane.py", LOADER_PENNYLANE)
        if mb is not None:
            zf.writestr("umap_model.joblib", mb)
        zf.writestr("README.txt", (
            "Reduced, encoded dataset from the BRIDGE app\n"
            "=============================================\n"
            f"{X.shape[0]} samples, {X.shape[1]} features, reduced by {red_info.get('method')} to "
            f"{Z.shape[1]} components, {enc_info.get('scheme')} encoding on {enc_info.get('qubits')} qubits.\n"
            "manifest.json holds the standardisation, the PCA components (if PCA) and the encoding\n"
            "ranges, so new samples can be transformed the same way; for UMAP, umap_model.joblib\n"
            "holds the fitted model (placement of new samples is approximate). See loader_*.py for use.\n"))
    return buf.getvalue()
