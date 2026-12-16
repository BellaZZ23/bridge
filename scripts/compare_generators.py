#!/usr/bin/env python3
"""
scripts/compare_generators.py
=============================
Compare the synthetic generator with other published methods against real
micro-CT (see trabecular/generator_comparison.py for the protocol).

Four steps, each resumable; results go to --out (default
output/generator_comparison):

  1. cubes      cut real scans into cubes, segment, screen out unusable ones
  2. calibrate  Tb.Th against length scale, per method
  3. run        measure every real cube and one matched synthetic cube per
                method (split over processes with --worker / --workers)
  4. report     statistics, figures, summary.json and metrics.csv

Typical use (scans as DICOM, NIfTI, TIFF stack or .npy):

  python scripts/compare_generators.py cubes --scans data/real/VOI*/*/*Scan1.dcm --voxel-um 39
  python scripts/compare_generators.py calibrate
  python scripts/compare_generators.py run --workers 2 --worker 0 &
  python scripts/compare_generators.py run --workers 2 --worker 1
  python scripts/compare_generators.py report --publish   # --publish: show it in the app

Use --methods to compare a subset, and --no-fe to skip the micro-FE (the
slowest part: about 20 s per cube at the default size).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from trabecular import generator_comparison as gc   # noqa: E402


# ── 1. Real cubes ────────────────────────────────────────────────────────────

def read_scan(path: str) -> np.ndarray:
    p = str(path)
    if p.lower().endswith(".dcm"):
        try:
            import pydicom
        except ImportError as exc:
            raise SystemExit("Reading DICOM needs pydicom: pip install pydicom") from exc
        return pydicom.dcmread(p).pixel_array
    from trabecular.benchmark import read_volume
    return read_volume(p)


def screen_cube(gray: np.ndarray, blur: float = 0.8):
    """Segment one cube (Gaussian blur + Otsu, islands < 50 voxels removed)
    and decide whether it is usable trabecular bone.

    Rejected: BV/TV outside 0.08-0.60; more than 1 % 'solid' bone (cortex or
    a filled region: bone fraction above 0.85 after a 4-voxel blur); and
    anything much brighter than bone, such as cement or a metal fragment
    (99.5th percentile more than one bone-marrow contrast above the bone
    median).
    """
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu
    g = ndi.gaussian_filter(gray.astype(np.float32), blur)
    mask = gc._remove_islands(g > threshold_otsu(g))
    bvtv = float(mask.mean())
    solid = float((ndi.gaussian_filter(mask.astype(np.float32), 4) > 0.85).mean())
    if 0 < bvtv < 1:
        bone, marrow = np.median(g[mask]), np.median(g[~mask])
        bright = float((np.percentile(g, 99.5) - bone) / max(bone - marrow, 1e-6))
    else:
        bright = np.inf
    ok = (0.08 < bvtv < 0.60) and solid < 0.01 and bright < 1.0
    return mask, {"bvtv": bvtv, "solid": solid, "bright": bright, "ok": bool(ok)}


def cmd_cubes(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    C = a.cube
    masks, rows = [], []
    for path in sorted(set(a.scans)):
        vol = read_scan(path)
        name = Path(path).stem
        spec = re.search(r"[Ss]pecimen\s*_?(\d+)", name)
        specimen = spec.group(1) if spec else name
        nz, ny, nx = vol.shape
        starts = lambda n: range(0, n - C + 1, C) if n >= 2 * C else [(n - C) // 2]
        for z in starts(nz):
            for y in starts(ny):
                for x in starts(nx):
                    m, info = screen_cube(vol[z:z + C, y:y + C, x:x + C])
                    info.update(scan=name, specimen=specimen, z=z, y=y, x=x)
                    rows.append(info)
                    if info["ok"]:
                        masks.append(m.astype(np.uint8))
        print(f"{name}: {sum(r['ok'] for r in rows if r['scan'] == name)} usable cubes")
    stack = np.stack(masks)
    np.save(out / "real_cubes.npy", stack)
    save_packed_cubes(out, stack)
    json.dump({"voxel_um": a.voxel_um, "cube": C,
               "cubes": [r for r in rows if r["ok"]], "rejected": [r for r in rows if not r["ok"]]},
              open(out / "real_cubes.json", "w"), indent=1)
    print(f"kept {len(masks)} of {len(rows)} cubes -> {out}")


def save_packed_cubes(out: Path, stack: np.ndarray) -> None:
    """A bit-packed copy of the real cubes (about 8x smaller), small enough to
    keep with the results and to sync; load_real_cubes falls back to it."""
    np.savez_compressed(out / "real_cubes_packed.npz", bits=np.packbits(stack.astype(bool)),
                        shape=np.array(stack.shape))


def load_real_cubes(out: Path) -> np.ndarray:
    if (out / "real_cubes.npy").exists():
        return np.load(out / "real_cubes.npy")
    z = np.load(out / "real_cubes_packed.npz")
    shape = tuple(int(v) for v in z["shape"])
    return np.unpackbits(z["bits"])[:int(np.prod(shape))].reshape(shape)


# ── 2. Calibration ───────────────────────────────────────────────────────────

def _meta(out: Path) -> dict:
    return json.load(open(out / "real_cubes.json"))


def cmd_calibrate(a):
    out = Path(a.out)
    meta = _meta(out)
    shape = (meta["cube"],) * 3
    path = out / "calibration.json"
    cals = json.load(open(path)) if path.exists() else {}
    for m in a.methods:
        if m in cals and not a.force:
            continue
        t = time.time()
        c = gc.build_calibration(m, shape, meta["voxel_um"], bvtv_grid=tuple(a.bvtv_grid))
        cals[m] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in c.items()}
        json.dump(cals, open(path, "w"), indent=1)
        print(f"{m}: Tb.Th {np.min(c['tbth_um']):.0f}-{np.max(c['tbth_um']):.0f} µm "
              f"({time.time() - t:.0f} s)")


# ── 3. Measure ───────────────────────────────────────────────────────────────

def _done(path: Path) -> set:
    if not path.exists():
        return set()
    return {(r["source"], r["cube"]) for r in map(json.loads, open(path)) if r}


def cmd_run(a):
    out = Path(a.out)
    meta = _meta(out)
    vox = meta["voxel_um"]
    cubes = load_real_cubes(out)
    cals = json.load(open(out / "calibration.json"))
    for m in a.methods:
        cals[m] = {k: np.asarray(v) if isinstance(v, list) else v for k, v in cals[m].items()}
    res_path = out / f"results_{a.worker}.jsonl"
    done = set().union(*[_done(p) for p in out.glob("results_*.jsonl")])
    # real cubes first: synthetic targets come from their measurements
    real_rows = {}
    for p in out.glob("results_*.jsonl"):
        for r in map(json.loads, open(p)):
            if r["source"] == "real":
                real_rows[r["cube"]] = r
    jobs = [("real", i) for i in range(len(cubes))] + \
           [(m, i) for m in a.methods for i in range(len(cubes))]
    mine = [j for k, j in enumerate(jobs) if k % a.workers == a.worker and j not in done]
    with open(res_path, "a") as fh:
        for src, i in mine:
            t = time.time()
            if src == "real":
                mask = cubes[i].astype(bool)
                extra = {}
            else:
                if i not in real_rows:     # wait for the other worker's real cube
                    while i not in real_rows:
                        time.sleep(5)
                        for p in out.glob("results_*.jsonl"):
                            for r in map(json.loads, open(p)):
                                if r["source"] == "real":
                                    real_rows[r["cube"]] = r
                tgt = real_rows[i]
                scale = gc.scale_for(cals[src], tgt["BVTV"], tgt["TbTh_um"])
                mask = gc.generate(src, cubes[i].shape, tgt["BVTV"], scale, seed=10_000 + i)
                extra = {"scale": scale}
            row = gc.measure(mask, vox, fe=not a.no_fe)
            row.update(extra, source=src, cube=i, seconds=round(time.time() - t, 1))
            if src == "real":
                real_rows[i] = row
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            if src != "real" and i < 2:
                np.save(out / f"example_{src}_{i}.npy", mask.astype(np.uint8))
            print(f"[{a.worker}] {src:15s} cube {i:3d}  {row['seconds']:5.1f} s")


def cmd_remeasure(a):
    """Re-measure Tb.Th, Tb.Sp, Tb.N and DA (or, with --what connd, the
    edge-corrected Conn.D) of every stored row with the current code, keeping
    everything else (FE moduli, SMI, ...).

    Each cube is rebuilt exactly as ``run`` made it (real cube i, or the
    generator with the stored scale and seed 10 000 + i); a row whose BV/TV
    does not reproduce is reported and left unchanged. Results go to
    ``--dest`` with the old values kept as TbTh_um_v1, TbSp_um_v1 and
    DA_fabric (the earlier DA definition).
    """
    out, dest = Path(a.out), Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    for f in ("real_cubes.json", "real_cubes_packed.npz", "calibration.json"):
        if (out / f).exists() and not (dest / f).exists():
            shutil.copy(out / f, dest / f)
    for f in out.glob("example_*.npy"):
        if not (dest / f.name).exists():
            shutil.copy(f, dest / f.name)
    from trabecular.fe.measurements import local_thickness_map
    vox = _meta(out)["voxel_um"]
    cubes = load_real_cubes(out)
    rows = [json.loads(l) for p in sorted(out.glob("results_*.jsonl")) for l in open(p) if l.strip()]
    res_path = dest / f"results_{a.worker}.jsonl"
    done = set().union(*[_done(p) for p in dest.glob("results_*.jsonl")])
    mine = [r for k, r in enumerate(rows) if k % a.workers == a.worker and (r["source"], r["cube"]) not in done]
    with open(res_path, "a") as fh:
        for r in mine:
            t = time.time()
            src, i = r["source"], r["cube"]
            if src == "real":
                m = cubes[i].astype(bool)
            else:
                tgt = next(q for q in rows if q["source"] == "real" and q["cube"] == i)
                m = gc.generate(src, cubes[i].shape, tgt["BVTV"], r["scale"], seed=10_000 + i)
            new = dict(r)
            if abs(float(m.mean()) - r["BVTV"]) > 1e-4:
                print(f"[{a.worker}] {src} cube {i}: BV/TV {m.mean():.4f} != stored {r['BVTV']:.4f}, kept")
                new["remeasured"] = False
            elif a.what == "connd":
                from trabecular.fe.measurements import euler_delta
                tv_mm3 = m.size * (vox / 1000.0) ** 3
                new.update(ConnD_raw_per_mm3=r["ConnD_per_mm3"],
                           ConnD_per_mm3=float((1.0 - euler_delta(m)) / tv_mm3), remeasured_connd=True)
            else:
                tb = float(local_thickness_map(m)[m].mean() * vox)
                sp = float(local_thickness_map(~m)[~m].mean() * vox)
                da, axis, _ = gc.mil_anisotropy(m)
                new.update(TbTh_um_v1=r["TbTh_um"], TbSp_um_v1=r["TbSp_um"], DA_fabric=r["DA"],
                           TbTh_um=tb, TbSp_um=sp, DA=da, MIL_axis_z=float(abs(axis[0])),
                           TbN_per_mm=1000.0 / (tb + sp), TbN_plate_per_mm=r["BVTV"] / (tb / 1000.0),
                           remeasured=True)
            fh.write(json.dumps(new) + "\n")
            fh.flush()
            if a.what == "connd":
                print(f"[{a.worker}] {src:15s} cube {i:3d}  Conn.D {r['ConnD_per_mm3']:.2f}->{new['ConnD_per_mm3']:.2f}  "
                      f"{time.time() - t:4.1f} s", flush=True)
            else:
                print(f"[{a.worker}] {src:15s} cube {i:3d}  Tb.Th {r['TbTh_um']:.0f}->{new['TbTh_um']:.0f}  "
                      f"DA {r['DA']:.2f}->{new['DA']:.2f}  {time.time() - t:4.1f} s", flush=True)


# ── 4. Report ────────────────────────────────────────────────────────────────

def cmd_report(a):
    out = Path(a.out)
    meta = _meta(out)
    rows = [gc.add_derived(json.loads(l))
            for p in sorted(out.glob("results_*.jsonl")) for l in open(p) if l.strip()]
    by = {}
    for r in rows:
        by.setdefault(r["source"], {})[r["cube"]] = r
    real_d = by.pop("real")
    idx = sorted(real_d)
    methods = [m for m in gc.METHODS if m in by and all(i in by[m] for i in idx)]
    real = [real_d[i] for i in idx]
    for r, c in zip(real, (meta["cubes"][i] for i in idx)):
        r["specimen"] = c["specimen"]
    nn = gc.nearest_other_specimen(real)
    synth = {m: [by[m][i] for i in idx] for m in methods}
    synth["real_other"] = [real[j] for j in nn]
    groups = np.array([r["specimen"] for r in real])
    metrics = [k for k in dict.fromkeys(gc.JUDGED + gc.CALIBRATED + gc.REPORTED + gc.ISOTROPIC + gc.ANISOTROPY)
               if k in real[0]]
    summary = gc.compare(real, synth, metrics=metrics, groups=groups)
    summary["n_real"] = len(real)
    summary["n_specimens"] = int(len(set(groups)))
    summary["voxel_um"] = meta["voxel_um"]
    summary["cube"] = meta["cube"]
    summary["calibration_error_um"] = {
        m: float(np.median([abs(s["TbTh_um"] - r["TbTh_um"]) for s, r in zip(synth[m], real)]))
        for m in synth}
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    if getattr(a, "publish", False):
        app_copy = {k: summary[k] for k in ("overall", "n_real", "n_specimens", "voxel_um", "cube")}
        app_copy["metrics"] = {m: {k: {"real_mean": v["real_mean"], "mean": v["mean"], "smd": v["smd"]}
                                   for k, v in res.items()} for m, res in summary["metrics"].items()}
        json.dump(app_copy, open(ROOT / "assets" / "generator_benchmark.json", "w"), indent=1)
        print(f"published to {ROOT / 'assets' / 'generator_benchmark.json'}")
    import csv
    with open(out / "metrics.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "cube", "specimen"] + metrics)
        for i, r in enumerate(real):
            w.writerow(["real", idx[i], r["specimen"]] + [r[k] for k in metrics])
        for m in methods:
            for i, r in zip(idx, synth[m]):
                w.writerow([m, i, ""] + [r[k] for k in metrics])
    _figures(out, real, synth, summary, metrics, meta)
    _overview_figure(out, summary)
    order = sorted(summary["overall"], key=lambda m: summary["overall"][m]["mean_abs_smd"])
    print(f"{'method':34s} |SMD|  W1/SD  rel.err  xi-RMS  C2ST | iso|SMD| isoC2ST | aniso|SMD|")
    for m in order:
        o = summary["overall"][m]
        print(f"{gc.LABELS[m]:34s} {o['mean_abs_smd']:5.2f} {o['mean_w1_sd']:6.2f} "
              f"{o['median_paired_rel_err']:7.2f} {o['corr_curve_rms']:7.3f} {o['c2st_accuracy']:5.2f} |"
              f" {o['iso_mean_abs_smd']:8.2f} {o['iso_c2st_accuracy']:7.2f} | {o['aniso_mean_abs_smd']:9.2f}")


COLOURS = {"ours": "#c2410c", "ours_c1": "#f59e0b", "ours_aniso": "#be123c", "ours_perf": "#9d174d", "ours_perf15": "#db2777", "ours_perf15_img": "#7e22ce", "blobs": "#6b7280", "spinodoid": "#2563eb",
           "gyroid": "#7c3aed", "voronoi_rods": "#059669", "voronoi_plates": "#0891b2",
           "real_other": "#111827", "real": "#111827"}


def _figures(out, real, synth, summary, metrics, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vox = meta["voxel_um"]
    methods = [m for m in synth if m != "real_other"]

    # metric distributions
    judged = [k for k in gc.JUDGED if k in real[0]]
    cols = 4
    rows_n = int(np.ceil(len(judged) / cols))
    fig, axs = plt.subplots(rows_n, cols, figsize=(3.4 * cols, 2.9 * rows_n))
    for ax, k in zip(axs.ravel(), judged):
        data = [[r[k] for r in real]] + [[r[k] for r in synth[m]] for m in methods]
        bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=False)
        for patch, m in zip(bp["boxes"], ["real"] + methods):
            patch.set_facecolor(COLOURS[m]); patch.set_alpha(0.55)
        ax.set_xticks(range(1, len(methods) + 2))
        ax.set_xticklabels(["Real"] + [gc.LABELS[m].split(" (")[0] for m in methods],
                           rotation=60, ha="right", fontsize=7)
        ax.set_title(gc.METRIC_LABELS[k], fontsize=9)
        ax.tick_params(axis="y", labelsize=7)
    for ax in axs.ravel()[len(judged):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "fig_metrics.png", dpi=200)
    plt.close(fig)

    # standardised differences heat map
    srcs = sorted(summary["overall"], key=lambda m: summary["overall"][m]["mean_abs_smd"])
    M = np.array([[summary["metrics"][s][k]["smd"] for k in judged] for s in srcs])
    fig, ax = plt.subplots(figsize=(1.0 + 0.75 * len(judged), 0.6 + 0.45 * len(srcs)))
    lim = 4.0
    im = ax.imshow(np.clip(M, -lim, lim), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(M[i, j]) > 2.5 else "black")
    ax.set_xticks(range(len(judged)))
    ax.set_xticklabels([gc.METRIC_LABELS[k] for k in judged], rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(srcs)))
    ax.set_yticklabels([gc.LABELS[s] for s in srcs], fontsize=8)
    fig.colorbar(im, ax=ax, label="difference from real (real SDs)", shrink=0.8)
    fig.tight_layout()
    fig.savefig(out / "fig_smd.png", dpi=200)
    plt.close(fig)

    # correlation functions
    r = np.arange(len(real[0]["xi_z"])) * vox / 1000.0
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, key, title in ((axs[0], "xi_xy", "In-plane"), (axs[1], "xi_z", "Axial")):
        ax.plot(r, np.mean([x[key] for x in real], axis=0), color="black", lw=2.2, label="Real")
        for m in methods:
            ax.plot(r, np.mean([x[key] for x in synth[m]], axis=0), color=COLOURS[m], lw=1.3,
                    label=gc.LABELS[m].split(" (")[0])
        ax.axhline(0, color="#999", lw=0.6)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("distance r (mm)")
    axs[0].set_ylabel("two-point correlation ξ(r)")
    axs[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_correlation.png", dpi=200)
    plt.close(fig)

    # example slices
    cubes = load_real_cubes(out)
    ex = [("real", cubes[0])] + [(m, np.load(out / f"example_{m}_0.npy"))
                                 for m in methods if (out / f"example_{m}_0.npy").exists()]
    fig, axs = plt.subplots(2, len(ex), figsize=(1.9 * len(ex), 4.0))
    for j, (m, v) in enumerate(ex):
        c = v.shape[1] // 2
        axs[0, j].imshow(v[v.shape[0] // 2], cmap="gray", interpolation="nearest")
        axs[1, j].imshow(v[:, c], cmap="gray", interpolation="nearest")
        axs[0, j].set_title("Real" if m == "real" else gc.LABELS[m].split(" (")[0], fontsize=8)
        for ax in axs[:, j]:
            ax.set_xticks([]); ax.set_yticks([])
    axs[0, 0].set_ylabel("transverse", fontsize=8)
    axs[1, 0].set_ylabel("axial", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_examples.png", dpi=200)
    plt.close(fig)


# One-slide overview for presentations: slices, ranking, stiffness anisotropy.
_SHORT = {"real_other": "Real bone, other specimen", "ours_perf": "This work: anisotropic, perforated 0.3",
          "ours_perf15": "This work: anisotropic, perforated 0.15",
          "ours_perf15_img": "This work: perforated 0.15, through imaging",
          "ours_aniso": "This work: anisotropic (2.0), close 1",
          "ours_c1": "This work: isotropic, close 1", "ours": "This work: isotropic, close 3",
          "voronoi_rods": "Voronoi rods", "voronoi_plates": "Voronoi plates", "gyroid": "Gyroid",
          "blobs": "Blobs (level-cut field)", "spinodoid": "Spinodoid"}


def _overview_figure(out, summary):
    """fig_overview.png: (A) axial slices of synthetic cubes matched to the same
    real cube, (B) overall agreement with real bone, (C) axial/transverse
    stiffness ratio against the real-bone band. Methods of this work in blue."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    O, M = summary["overall"], summary["metrics"]
    INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
    OURS, OTHER, FLOOR = "#2a78d6", "#b9b8b1", "#52514e"
    col = lambda m: OURS if m.startswith("ours") else (FLOOR if m == "real_other" else OTHER)
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID})
    fig = plt.figure(figsize=(13.3, 7.4), facecolor="white")
    fig.text(0.03, 0.955, "Synthetic trabecular bone: generator benchmark against real micro-CT",
             fontsize=14, weight="bold")
    fig.text(0.03, 0.918, f"{summary['n_real']} real cubes ({summary['cube'] * summary['voxel_um'] / 1000:.1f} mm, "
             f"{summary['voxel_um']:.0f} µm, {summary['n_specimens']} specimens). Every method matched on BV/TV "
             "and Tb.Th, then judged on 10 untuned measures incl. micro-FE stiffness.", fontsize=9.5, color=INK2)
    fig.text(0.03, 0.865, "A  Axial slices (axis 0 vertical; bone white) of cubes matched to the same real cube",
             fontsize=10, weight="bold")
    wanted = {"ours_perf": "This work, perforated", "ours_aniso": "This work, anisotropic",
              "ours_c1": "This work, isotropic",
              "ours": "This work, close 3", "voronoi_rods": "Voronoi rods", "gyroid": "Gyroid",
              "blobs": "Blobs", "spinodoid": "Spinodoid", "voronoi_plates": "Voronoi plates"}
    if (out / "example_ours_aniso_0.npy").exists():
        wanted.pop("ours")          # keep one isotropic version of this work
    ex = [("Real bone", load_real_cubes(out)[0])]
    for m, title in wanted.items():
        f = out / f"example_{m}_0.npy"
        if f.exists() and len(ex) < 6:
            ex.append((title, np.load(f)))
    w, gap = 0.135, 0.026
    for j, (t, v) in enumerate(ex):
        ax = fig.add_axes([0.03 + j * (w + gap), 0.55, w, 0.27])
        ax.imshow(v[:, v.shape[1] // 2], cmap="gray", interpolation="nearest")   # bone white
        ax.set_title(t, fontsize=9.5, color=OURS if t.startswith("This") else INK)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(GRID)
    order = sorted(O, key=lambda m: O[m]["mean_abs_smd"])
    y = np.arange(len(order))[::-1]
    bot, hgt = 0.08, 0.38
    for yi, m in zip(y, order):
        fig.text(0.255, bot + hgt * (yi + 0.5) / len(order), _SHORT.get(m, m), ha="right", va="center",
                 fontsize=8.8, color=OURS if m.startswith("ours") else INK2,
                 weight="bold" if m.startswith("ours") else "normal")

    def tidy(ax):
        ax.set_ylim(-0.5, len(order) - 0.5)
        ax.set_yticks([])
        ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)

    ax = fig.add_axes([0.265, bot, 0.33, hgt])
    vals = [O[m]["mean_abs_smd"] for m in order]
    ax.barh(y, vals, color=[col(m) for m in order], height=0.62)
    for yi, v in zip(y, vals):
        ax.text(v + 0.06, yi, f"{v:.2f}", va="center", fontsize=8.5, color=INK2)
    ax.set_xlim(0, max(vals) * 1.13)
    ax.set_xlabel("mean |difference from real bone| (real SDs; lower is better)")
    tidy(ax)
    ax.set_title("B  Overall agreement with real bone", loc="left", fontsize=10, weight="bold", pad=10)
    if "E_ratio" in M[order[0]]:
        ax = fig.add_axes([0.645, bot, 0.33, hgt])
        r = M[order[0]]["E_ratio"]
        ax.axvspan(r["real_mean"] - r["real_sd"], r["real_mean"] + r["real_sd"], color="#ecebe7", zorder=0)
        ax.axvline(r["real_mean"], color=FLOOR, lw=1.2, zorder=1)
        ax.scatter([M[m]["E_ratio"]["mean"] for m in order], y, s=70, color=[col(m) for m in order],
                   zorder=3, edgecolor="white", linewidth=1.5)
        ax.text(r["real_mean"] + r["real_sd"] + 0.03, y[-1], "real bone mean ± SD", va="center",
                fontsize=8, color=INK2)
        ax.set_xlim(0.7, max(2.7, r["real_mean"] + r["real_sd"] + 0.6))
        ax.set_xlabel("axial / transverse apparent modulus (micro-FE)")
        tidy(ax)
        ax.set_title(f"C  Stiffness anisotropy (real bone ≈ {r['real_mean']:.1f})", loc="left",
                     fontsize=10, weight="bold", pad=10)
    fig.savefig(out / "fig_overview.png", dpi=200, facecolor="white")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(ROOT / "output" / "generator_comparison"))
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cubes")
    c.add_argument("--scans", nargs="+", required=True)
    c.add_argument("--voxel-um", type=float, required=True)
    c.add_argument("--cube", type=int, default=96)
    k = sub.add_parser("calibrate")
    k.add_argument("--methods", nargs="+", default=list(gc.METHODS), choices=gc.METHODS)
    k.add_argument("--bvtv-grid", nargs="+", type=float, default=[0.30, 0.38, 0.46])
    k.add_argument("--force", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--methods", nargs="+", default=list(gc.METHODS), choices=gc.METHODS)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--worker", type=int, default=0)
    r.add_argument("--no-fe", action="store_true")
    rm = sub.add_parser("remeasure", help="re-measure Tb.Th, Tb.Sp, Tb.N and DA with the current code")
    rm.add_argument("--dest", required=True)
    rm.add_argument("--workers", type=int, default=1)
    rm.add_argument("--worker", type=int, default=0)
    rm.add_argument("--what", choices=["morphometrics", "connd"], default="morphometrics",
                    help="morphometrics: Tb.Th, Tb.Sp, Tb.N and DA; connd: edge-corrected Conn.D only")
    rp = sub.add_parser("report")
    rp.add_argument("--publish", action="store_true",
                    help="also copy the summary to assets/generator_benchmark.json, "
                         "which the generator page shows")
    a = p.parse_args(argv)
    {"cubes": cmd_cubes, "calibrate": cmd_calibrate, "run": cmd_run, "remeasure": cmd_remeasure, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
