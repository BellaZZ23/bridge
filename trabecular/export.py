"""
trabecular.export
=================
Export of everything the app has computed in a session, as one ZIP file.

The app keeps its results in Streamlit's session state. ``available_items``
looks there for the results it knows about (generated and real volumes,
masks, morphometrics, FE results, strain fields) and ``build_bundle`` writes
the ones chosen into a ZIP with:

* volumes as NIfTI (.nii.gz, voxel size in the header, opens in Fiji, 3D
  Slicer, ITK-SNAP, Python), multi-page TIFF (ImageJ spacing tags) or NumPy
  (.npy, exact array, Z-Y-X order);
* morphometrics and FE summaries as JSON and CSV;
* FE element results as a CSV (centroid and all strain components);
* ``manifest.json`` and ``README.txt`` describing every file, the voxel
  sizes, the axis order and the app version, so the bundle can be read
  without the app.

No Streamlit imports: the module works on any mapping, so it is testable on
its own.
"""
from __future__ import annotations

import csv
import io
import json
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

FORMATS = {
    "nifti": "NIfTI (.nii.gz)",
    "tiff": "TIFF stack (.tif)",
    "npy": "NumPy (.npy)",
}


def available_formats() -> dict:
    """The volume formats whose writer is installed (NumPy always is)."""
    out = {}
    for key, module in (("nifti", "nibabel"), ("tiff", "tifffile")):
        try:
            __import__(module)
            out[key] = FORMATS[key]
        except ImportError:
            pass
    out["npy"] = FORMATS["npy"]
    return out


STRAIN_COMPONENTS = ("eps_von_mises", "eps_max_principal", "eps_xx", "eps_yy",
                     "eps_zz", "eps_xy", "eps_xz", "eps_yz")


@dataclass
class ExportItem:
    key: str
    label: str
    kind: str                 # "volume", "mask", "table", "fe"
    data: object
    voxel_um: float | None = None
    note: str = ""
    extra: dict = field(default_factory=dict)


# ── What is available ────────────────────────────────────────────────────────

def _get(state, key, default=None):
    # Streamlit's session state, a dict, or a test proxy that has no .get()
    try:
        return state.get(key, default)
    except Exception:
        pass
    try:
        return state[key] if key in state else default
    except Exception:
        return default


def _scalars(d: dict) -> dict:
    """The plain numbers and strings of a results dict (arrays dropped)."""
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, (bool, int, float, str)) or v is None:
            out[k] = v
        elif isinstance(v, (np.integer, np.floating, np.bool_)):
            out[k] = v.item()
        elif isinstance(v, (list, tuple)) and len(v) <= 8 and all(
                isinstance(x, (int, float, np.integer, np.floating)) for x in v):
            out[k] = [float(x) for x in v]
    return out


def available_items(state) -> list:
    """Results present in a session-state mapping, most useful first."""
    items = []
    vol = _get(state, "bone_volume")
    if isinstance(vol, dict) and vol.get("bone_mask") is not None:
        vox = float(vol.get("voxel_um") or 39.0)
        items.append(ExportItem("generated_mask", "Generated bone mask", "mask",
                                np.asarray(vol["bone_mask"]), vox,
                                "Binary synthetic trabecular bone (1 = bone)."))
        meta = {"morphometrics": _scalars(vol.get("morphometrics")),
                "calibration": _scalars(vol.get("calibration")),
                "seed": vol.get("seed"), "aniso_ratio": vol.get("aniso_ratio", 1.0),
                "shape_zyx": [int(n) for n in np.shape(vol["bone_mask"])], "voxel_um": vox}
        for k in ("tbth_target_um", "tbth_achieved_um", "tbth_converged"):
            if k in vol:
                meta[k] = vol[k]
        arch = _get(state, "gen_architecture")
        if arch:
            meta["architecture"] = _scalars(arch)
        items.append(ExportItem("generated_morphometrics", "Generated volume: morphometrics and settings",
                                "table", meta))
    gray = _get(state, "pipeline_gray")
    if gray is not None:
        vmm = _get(state, "pipeline_voxel_mm")
        vox = float(vmm) * 1000.0 if vmm else (float(vol.get("voxel_um", 39.0)) if isinstance(vol, dict) else 39.0)
        items.append(ExportItem("synthetic_greyscale", "Synthetic greyscale micro-CT", "volume",
                                np.asarray(gray), vox, "Simulated 8-bit micro-CT of the generated mask."))
    real = _get(state, "real_volume")
    rvox = _get(state, "real_voxel_um")
    if real is not None:
        items.append(ExportItem("real_scan", "Loaded scan (8-bit, as used in the app)", "volume",
                                np.asarray(real), float(rvox or 0) or None,
                                "Uploaded scan after conversion to 8 bit and any binning."))
    rmask = _get(state, "real_bone_mask")
    if rmask is not None:
        items.append(ExportItem("real_mask", "Segmented bone mask of the scan", "mask",
                                np.asarray(rmask), float(rvox or 0) or None,
                                "Binary segmentation of the loaded scan (1 = bone)."))
    tmask = _get(state, "real_bone_mask_trabecular")
    if tmask is not None:
        items.append(ExportItem("real_mask_trabecular", "Trabecular region mask (ROI)", "mask",
                                np.asarray(tmask), float(rvox or 0) or None,
                                "Bone mask restricted to the trabecular region."))
    morph = _get(state, "real_morphometrics")
    if morph:
        items.append(ExportItem("real_morphometrics", "Morphometrics of the scan", "table",
                                {"morphometrics": _scalars(morph), "voxel_um": rvox}))
    reg = _get(state, "registered_volume")
    if reg is not None:
        items.append(ExportItem("registered_scan", "Registered moving scan", "volume",
                                np.asarray(reg), float(rvox or 0) or None,
                                "Moving scan after rigid registration to the reference."))
    for key, label in (("fe_results", "FE results (FE solver page)"),
                       ("pipeline_fe", "FE results (pipeline page)")):
        fe = _get(state, key)
        if isinstance(fe, dict) and "strain_field" in fe:
            if key == "fe_results":
                mask, vmm = _get(state, "fe_bone_mask"), _get(state, "fe_voxel_mm")
            else:
                mask, vmm = _get(state, "pipeline_mask"), _get(state, "pipeline_voxel_mm")
            if mask is None or not vmm:
                continue
            items.append(ExportItem(key, label, "fe", fe, float(vmm) * 1000.0,
                                    "Summary, per-element strains and strain volumes.",
                                    {"mask": np.asarray(mask)}))
            break                       # the FE page result supersedes the pipeline's
    sv = _get(state, "strain_volume_3d")
    if sv is not None and not any(i.kind == "fe" for i in items):
        vmm = _get(state, "fe_voxel_mm_3d") or _get(state, "fe_voxel_mm")
        items.append(ExportItem("strain_volume", f"Strain / displacement field ({_get(state, 'strain_label_3d', 'field')})",
                                "volume", np.asarray(sv, dtype=np.float32),
                                float(vmm) * 1000.0 if vmm else (float(rvox or 0) or None),
                                "Field shown in the 3D viewer."))
    dvc = _get(state, "dvc_result")
    if isinstance(dvc, dict) and "u" in dvc:
        items.append(ExportItem("dvc_results", "DVC results (block table, strains, displacement)", "dvc",
                                dvc, dvc.get("voxel_um"),
                                "Digital volume correlation: summary, per-block table and dense "
                                "displacement volumes."))
    bs = _get(state, "bridge_samples")
    if bs and _get(state, "bridge_kind") == "synthetic":
        items.append(ExportItem("datasets", f"Synthetic datasets ({len(bs)} samples, one file each)",
                                "dataset", bs, None, "Dimension reduction page: one folder per group.",
                                {"spec": _get(state, "bridge_spec")}))
    br = _get(state, "bridge_reduced")
    if bs and isinstance(br, dict) and "Z" in br:
        items.append(ExportItem("quantum_ready", "Reduced and encoded features",
                                "bridge", br, None, "Features, components, encoding and manifest.",
                                {"samples": bs, "spec": _get(state, "bridge_spec"),
                                 "scheme": _get(state, "br_scheme") or "angle"}))
    samples = _get(state, "generated_samples")
    if samples:
        items.append(ExportItem("generated_samples", f"Batch of generated samples ({len(samples)})",
                                "samples", samples, None, "Masks and greyscales of each sample."))
    return items


# ── Writers ──────────────────────────────────────────────────────────────────

def volume_bytes(arr: np.ndarray, voxel_um: float | None, fmt: str = "nifti"):
    """(file extension, bytes) for one (Z, Y, X) volume."""
    a = np.asarray(arr)
    if a.dtype == bool:
        a = a.astype(np.uint8)
    if a.dtype == np.float64:
        a = a.astype(np.float32)
    vox = float(voxel_um) if voxel_um else 1.0
    if fmt == "npy":
        buf = io.BytesIO()
        np.save(buf, np.ascontiguousarray(a))
        return ".npy", buf.getvalue()
    if fmt == "tiff":
        import tifffile
        buf = io.BytesIO()
        tifffile.imwrite(buf, np.ascontiguousarray(a), imagej=True,
                         resolution=(1.0 / vox, 1.0 / vox),
                         metadata={"spacing": vox, "unit": "um", "axes": "ZYX"})
        return ".tif", buf.getvalue()
    if fmt == "nifti":
        import gzip
        import nibabel as nib
        mm = vox / 1000.0
        img = nib.Nifti1Image(np.ascontiguousarray(a.transpose(2, 1, 0)),
                              np.diag([mm, mm, mm, 1.0]))
        img.header.set_xyzt_units("mm")
        return ".nii.gz", gzip.compress(img.to_bytes(), compresslevel=6)
    raise ValueError(f"unknown format {fmt!r}; choose from {list(FORMATS)}")


def _csv_bytes(rows, header) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue().encode()


def _flat_rows(d: dict, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _flat_rows(v, f"{prefix}{k}.")
        else:
            yield [f"{prefix}{k}", v]


def _fe_files(item: ExportItem, fmt: str):
    from trabecular.fe.common import strain_to_voxels
    fe, mask, vox = item.data, item.extra["mask"], item.voxel_um
    sf = fe["strain_field"]
    summary = _scalars(fe)
    summary.pop("solution", None)
    summary["voxel_um"] = vox
    summary["shape_zyx"] = [int(n) for n in mask.shape]
    summary["units"] = {"apparent_modulus": "MPa", "apparent_shear_modulus": "MPa",
                        "voigt_bound": "MPa", "reaction_force": "N", "E_bone": "MPa",
                        "strains": "dimensionless (tensor shear components)"}
    yield "fe_summary.json", json.dumps(summary, indent=1, default=float).encode()
    comps = [c for c in STRAIN_COMPONENTS if c in sf]
    cen = np.asarray(sf["centroids"], dtype=float)
    rows = np.column_stack([cen] + [np.asarray(sf[c], dtype=float) for c in comps])
    yield "fe_elements.csv", _csv_bytes((["%.6g" % x for x in r] for r in rows),
                                        ["x_mm", "y_mm", "z_mm"] + comps)
    for c in comps:
        vol = strain_to_voxels(sf, mask.shape, vox / 1000.0, c).astype(np.float32)
        ext, data = volume_bytes(vol, vox, fmt)
        yield f"fe_strain_{c.replace('eps_', '')}{ext}", data
    ext, data = volume_bytes(mask.astype(np.uint8), vox, fmt)
    yield f"fe_mask{ext}", data


def _dvc_files(item: ExportItem, fmt: str):
    from trabecular.dvc_workflow import points_table
    res, vox = item.data, item.voxel_um
    summary = {k: v for k, v in (res.get("summary") or {}).items()}
    summary.update({"mode": res.get("mode"), "source": res.get("source"),
                    "imposed_field": res.get("field"), "imposed_field_settings": res.get("field_params"),
                    "fe": res.get("fe"),
                    "units": {"displacement": "voxels (and um where named)",
                              "strain": "dimensionless small strain (tensor shear)"},
                    "components": "z, y, x; z is the slice axis"})
    yield "dvc_summary.json", json.dumps(summary, indent=1, default=float).encode(), \
        "Settings, run time, mean displacement and strain, and errors for a known deformation."
    header, rows = points_table(res, vox)
    yield "dvc_blocks.csv", _csv_bytes((["%.6g" % x for x in r] for r in rows), header), \
        "One row per block centre: position, displacement, strain (NaN where a block was rejected)."
    dense = res.get("dense_u")
    if dense is not None:
        for d, name in enumerate(("uz", "uy", "ux")):
            ext, data = volume_bytes(np.asarray(dense[d], np.float32), vox, fmt)
            yield f"dvc_{name}_voxels{ext}", data, f"Dense {name} displacement (voxels), linear between blocks."
    true = res.get("u_true")
    if true is not None:
        for d, name in enumerate(("uz", "uy", "ux")):
            ext, data = volume_bytes(np.asarray(true[d], np.float32), vox, fmt)
            yield f"imposed_{name}_voxels{ext}", data, f"Imposed (known) {name} displacement (voxels)."
    for key, desc in (("reference", "Reference scan used by the DVC."),
                      ("deformed", "Deformed scan used by the DVC.")):
        if res.get(key) is not None:
            ext, data = volume_bytes(np.asarray(res[key], np.float32), vox, fmt)
            yield f"{key}{ext}", data, desc


def _sub_bundle(item: ExportItem, fmt: str, app_version: str) -> bytes:
    if item.kind == "dataset":
        from trabecular.datasets import dataset_bundle
        return dataset_bundle(item.data, item.extra.get("spec"), fmt, app_version)
    from trabecular.bridge import bridge_bundle, encode
    from trabecular.datasets import sample_id
    red, samples = item.data, item.extra["samples"]
    E, einfo = encode(red["Z"], item.extra.get("scheme", "angle"))
    ids = [sample_id(s) if s.get("index") is not None else str(i) for i, s in enumerate(samples)]
    return bridge_bundle(ids, [s["group"] for s in samples], red["X"], red["names"], red["Z"],
                         red["info"], E, einfo, meta=item.extra.get("spec"), app_version=app_version)


def build_bundle(items, fmt: str = "nifti", app_version: str = "unknown",
                 settings: dict | None = None) -> bytes:
    """ZIP of the chosen items with a manifest and a README."""
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}")
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "app_version": app_version, "volume_format": FORMATS[fmt],
                "axis_order": "files are Z, Y, X slices (NIfTI: X, Y, Z with voxel size in mm)",
                "settings": settings or {}, "files": []}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        def add(name, data, item, desc):
            zf.writestr(name, data)
            manifest["files"].append({"file": name, "from": item.label, "description": desc,
                                      "voxel_um": item.voxel_um})
        for it in items:
            if it.kind in ("volume", "mask"):
                ext, data = volume_bytes(it.data, it.voxel_um, fmt)
                add(f"{it.key}{ext}", data, it, it.note)
            elif it.kind == "table":
                add(f"{it.key}.json", json.dumps(it.data, indent=1, default=float).encode(), it,
                    "All values as JSON.")
                add(f"{it.key}.csv", _csv_bytes(_flat_rows(it.data), ["quantity", "value"]), it,
                    "The same values as a two-column table.")
            elif it.kind == "fe":
                for name, data in _fe_files(it, fmt):
                    add(f"{it.key}/{name}", data, it, it.note)
            elif it.kind == "dvc":
                for name, data, desc in _dvc_files(it, fmt):
                    add(f"{it.key}/{name}", data, it, desc)
            elif it.kind in ("dataset", "bridge"):
                sub = _sub_bundle(it, fmt, app_version)
                with zipfile.ZipFile(io.BytesIO(sub)) as zsub:
                    for name in zsub.namelist():
                        add(f"{it.key}/{name}", zsub.read(name), it, it.note)
            elif it.kind == "samples":
                for s in it.data:
                    v = s.get("volume", {})
                    vox = float(v.get("voxel_um", 39.0)) if isinstance(v, dict) else 39.0
                    seed = s.get("seed", "x")
                    if isinstance(v, dict) and v.get("bone_mask") is not None:
                        ext, data = volume_bytes(v["bone_mask"], vox, fmt)
                        add(f"samples/seed{seed}_mask{ext}", data, it, "Sample bone mask.")
                    if s.get("grayscale") is not None:
                        ext, data = volume_bytes(s["grayscale"], vox, fmt)
                        add(f"samples/seed{seed}_greyscale{ext}", data, it, "Sample greyscale.")
        zf.writestr("manifest.json", json.dumps(manifest, indent=1, default=float))
        zf.writestr("README.txt", _readme(manifest))
    return buf.getvalue()


def _readme(manifest: dict) -> str:
    lines = [
        "Trabecular bone analysis: exported results",
        "=" * 44,
        f"Created {manifest['created_utc']} with app version {manifest['app_version']}.",
        f"Volumes: {manifest['volume_format']}. {manifest['axis_order']}.",
        "Masks: 1 = bone, 0 = marrow. Strains are dimensionless; shear components are",
        "tensor shears (half the engineering shear). FE summary units are in fe_summary.json.",
        "",
        "Files",
        "-----",
    ]
    for f in manifest["files"]:
        vox = f" ({f['voxel_um']:.2f} um voxels)" if f.get("voxel_um") else ""
        lines.append(f"{f['file']}{vox}: {f['description']}")
    lines += ["", "manifest.json lists the same information in machine-readable form."]
    return "\n".join(lines) + "\n"
