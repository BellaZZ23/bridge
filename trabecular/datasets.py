"""
trabecular.datasets
===================
Many synthetic samples at once, in one or more groups.

A *group* is a set of samples drawn from the same parameter ranges (BV/TV,
Tb.Th, anisotropy), for example "low BV/TV" and "high BV/TV" for a
classifier, or "isotropic" and "vertebral". Each sample gets its own seed and
its own parameters drawn uniformly from the group's ranges (or spread evenly
across them), is generated with Tb.Th matched to its target, measured, and
can be written as its own files.

``dataset_bundle`` writes everything as a ZIP: one folder per group with a
mask (and optionally a simulated micro-CT greyscale) per sample, plus
``dataset.csv`` (one row per sample: group, seed, targets, achieved values,
morphometrics) and ``manifest.json``. ``scripts/make_dataset.py`` does the
same from the command line and writes to a folder, for sets too large for the
browser.

No Streamlit imports.
"""
from __future__ import annotations

import csv
import io
import json
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import numpy as np


@dataclass
class Group:
    name: str = "group_1"
    n: int = 10
    bvtv: tuple = (0.25, 0.40)
    tbth_um: tuple = (150.0, 220.0)
    aniso: tuple = (1.0, 1.0)
    perforation: float = 0.0          # see generate_bone_volume
    sampling: str = "random"          # "random" (uniform) or "even" (evenly spread)


@dataclass
class DatasetSpec:
    groups: list = field(default_factory=lambda: [Group()])
    shape_zyx: tuple = (64, 64, 64)
    voxel_um: float = 39.0
    seed: int = 1
    close_iters: int = 1
    greyscale: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["groups"] = [asdict(g) if not isinstance(g, dict) else g for g in self.groups]
        return d


def _values(lo, hi, n, rng, mode):
    lo, hi = float(lo), float(hi)
    if hi < lo:
        lo, hi = hi, lo
    if mode == "even":
        v = np.linspace(lo, hi, n) if n > 1 else np.array([(lo + hi) / 2])
        return rng.permutation(v)
    return rng.uniform(lo, hi, n)


def sample_parameters(spec: DatasetSpec) -> list:
    """One dict per sample: group, index, seed and its target parameters."""
    rng = np.random.default_rng(int(spec.seed))
    out = []
    for gi, g in enumerate(spec.groups):
        g = g if isinstance(g, Group) else Group(**g)
        n = int(g.n)
        bv = _values(*g.bvtv, n, rng, g.sampling)
        th = _values(*g.tbth_um, n, rng, g.sampling)
        an = _values(*g.aniso, n, rng, g.sampling)
        for i in range(n):
            out.append({"group": g.name, "index": i,
                        "seed": int(spec.seed) * 100003 + gi * 10007 + i,
                        "bvtv_target": float(bv[i]), "tbth_target_um": float(th[i]),
                        "aniso_ratio": float(an[i]), "perforation": float(g.perforation)})
    return out


def _sigma_guess(tbth_um, voxel_um, bvtv):
    # Tb.Th grows roughly in proportion to the field scale; about 0.9 voxel of
    # Tb.Th per unit of base_sigma at 39 µm and BV/TV 0.3-0.4 (measured).
    return float(np.clip(tbth_um / voxel_um / (1.6 + 1.4 * bvtv), 0.8, 8.0))


def generate_sample(p: dict, shape_zyx, voxel_um: float, close_iters: int = 1,
                    greyscale: bool = False, iters: int = 3, tol_um: float = 8.0) -> dict:
    """Generate one sample with Tb.Th matched to its target (proportional
    updates of the field scale) and measure it."""
    from trabecular.fe.coupling import generate_bone_volume
    from trabecular.fe.measurements import local_thickness_map
    nz, ny, nx = (int(s) for s in shape_zyx)
    sigma = _sigma_guess(p["tbth_target_um"], voxel_um, p["bvtv_target"])
    best = None
    for _ in range(int(iters)):
        vol = generate_bone_volume(nx=nx, ny=ny, nz=nz, target_bvtv=p["bvtv_target"],
                                   voxel_um=voxel_um, base_sigma=sigma, seed=p["seed"],
                                   close_iters=close_iters, aniso_ratio=p["aniso_ratio"],
                                   perforation=p.get("perforation", 0.0),
                                   min_component=max(50, int(400 * nx * ny * nz / 128 ** 3)),
                                   verbose=False, measure=False)
        m = np.asarray(vol["bone_mask"]).astype(bool)
        th = float(local_thickness_map(m)[m].mean() * voxel_um) if m.any() else 0.0
        err = th - p["tbth_target_um"]
        if best is None or abs(err) < abs(best[2]):
            best = (m, sigma, err, th)
        if abs(err) <= tol_um or th <= 0:
            break
        sigma = float(np.clip(sigma * p["tbth_target_um"] / th, 0.6, 12.0))
    m, sigma, err, th = best
    out = dict(p)
    out.update({"mask": m.astype(np.uint8), "base_sigma": sigma, "bvtv": float(m.mean()),
                "tbth_um": th, "voxel_um": float(voxel_um)})
    if greyscale:
        from trabecular.fe.coupling import generate_grayscale
        out["greyscale"] = np.asarray(generate_grayscale(m.astype(np.uint8), seed=p["seed"]),
                                      dtype=np.uint8)
    return out


def generate_dataset(spec: DatasetSpec, measure: bool = True, progress=None) -> list:
    """All samples of a spec. ``progress(i, n)`` is called after each one."""
    params = sample_parameters(spec)
    out = []
    for i, p in enumerate(params):
        s = generate_sample(p, spec.shape_zyx, spec.voxel_um, spec.close_iters, spec.greyscale)
        if measure:
            from trabecular.bridge import morphometric_features
            s["morphometrics"] = morphometric_features(s["mask"], spec.voxel_um)
        out.append(s)
        if progress:
            progress(i + 1, len(params))
    return out


TABLE_KEYS = ("group", "index", "seed", "bvtv_target", "tbth_target_um", "aniso_ratio",
              "perforation", "base_sigma", "bvtv", "tbth_um")


def table(samples) -> tuple:
    """(header, rows) of the dataset table."""
    morph = sorted({k for s in samples for k in (s.get("morphometrics") or {})})
    header = ["sample"] + list(TABLE_KEYS) + [f"m_{k}" for k in morph]
    rows = []
    for s in samples:
        rows.append([sample_id(s)] + [s.get(k) for k in TABLE_KEYS] +
                    [(s.get("morphometrics") or {}).get(k) for k in morph])
    return header, rows


def sample_id(s) -> str:
    return f"{s['group']}_{int(s['index']):03d}"


def dataset_bundle(samples, spec: DatasetSpec | dict | None = None, fmt: str = "nifti",
                   app_version: str = "unknown") -> bytes:
    """ZIP with one folder per group, one file per sample volume, and the table."""
    from trabecular.export import volume_bytes
    buf = io.BytesIO()
    files = []
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for s in samples:
            sid = sample_id(s)
            ext, data = volume_bytes(s["mask"], s["voxel_um"], fmt)
            name = f"{s['group']}/{sid}_mask{ext}"
            zf.writestr(name, data)
            files.append(name)
            if s.get("greyscale") is not None:
                ext, data = volume_bytes(s["greyscale"], s["voxel_um"], fmt)
                name = f"{s['group']}/{sid}_greyscale{ext}"
                zf.writestr(name, data)
                files.append(name)
        header, rows = table(samples)
        sb = io.StringIO()
        w = csv.writer(sb)
        w.writerow(header)
        for r in rows:
            w.writerow(["" if v is None else ("%.6g" % v if isinstance(v, float) else v) for v in r])
        zf.writestr("dataset.csv", sb.getvalue())
        spec_d = spec.to_dict() if isinstance(spec, DatasetSpec) else (spec or {})
        zf.writestr("manifest.json", json.dumps({
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "app_version": app_version, "n_samples": len(samples), "spec": spec_d,
            "axis_order": "Z, Y, X (NIfTI: X, Y, Z with voxel size in mm)",
            "masks": "1 = bone, 0 = marrow", "files": files}, indent=1, default=float))
        zf.writestr("README.txt", (
            "Synthetic trabecular bone dataset from the BRIDGE app\n"
            "========================================================\n"
            f"{len(samples)} samples in {len({s['group'] for s in samples})} group(s); one folder per group.\n"
            "dataset.csv: one row per sample with its targets (bvtv_target, tbth_target_um,\n"
            "aniso_ratio), what was achieved (bvtv, tbth_um) and morphometrics (m_*).\n"
            "manifest.json: the settings used, so the set can be regenerated exactly.\n"))
    return buf.getvalue()
