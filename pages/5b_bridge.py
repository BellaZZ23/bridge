"""
Page: Dimension reduction (the quantum bridge)
==============================================
Build one or more datasets, reduce each sample to a few numbers, and export
them in a form a quantum model can load.

  1. Datasets      synthetic groups generated here (one file per sample),
                   cubes cut from the loaded scan, or cubes of a strain map
  2. Reduce        morphometric or image features -> PCA / UMAP / t-SNE
  3. Export        angle or amplitude encoding, qubit count, ZIP with manifest
  4. Published     the published quantum-kernel result (preprint)

The computation is in trabecular/datasets.py and trabecular/bridge.py.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "fe_coupling"))

from trabecular import bridge as B  # noqa: E402
from trabecular import datasets as D  # noqa: E402

st.set_page_config(page_title="Dimension reduction", page_icon=":material/biotech:", layout="wide")
from ui_style import inject_css, metric_row, page_header, qic_pipeline_sidebar, track  # noqa: E402

inject_css()
qic_pipeline_sidebar()
page_header(
    title="Dimension reduction",
    subtitle="Build datasets, reduce each sample to a few numbers, and export them ready "
             "for a quantum model.",
    label="Stage 5 · Quantum bridge",
)
ss = st.session_state
COLORS = ["#1D5C8C", "#E0662E", "#2E8B57", "#8E5BB5", "#B8860B", "#C0392B"]

st.markdown(
    "A quantum circuit can load only a handful of numbers per sample (one angle per qubit, "
    "or 2ⁿ amplitudes on n qubits), while a micro-CT cube or strain map has hundreds of "
    "thousands of voxels. This page is the bridge between the two: it turns each sample into "
    "a feature vector (its morphometrics, or the image itself at low resolution; a strain map "
    "is treated like a greyscale image), reduces the vectors to a few components and scales "
    "them for a circuit. The download holds everything needed to load the data into Qiskit "
    "or PennyLane and to transform new samples the same way. No quantum computation runs here.")

tab_data, tab_reduce, tab_export, tab_pub = st.tabs(
    ["1 · Datasets", "2 · Reduce", "3 · Reduced, encoded export", "Published results"])


def _app_version():
    try:
        from ui_style import _app_version as v
        return v()
    except Exception:
        return "unknown"


# ══════════════════════════════════════════════════════════════
# 1. DATASETS
# ══════════════════════════════════════════════════════════════
with tab_data:
    src = st.radio("Samples from", ["Synthetic groups (generated here)", "Cubes of the loaded scan",
                                    "Cubes of a strain or displacement map"],
                   horizontal=True, key="br_source")

    if src.startswith("Synthetic"):
        st.markdown(
            "Each **group** is a set of samples drawn from its own ranges, for example two "
            "groups with low and high BV/TV for a classifier. Every sample has its own seed "
            "and is generated with Tb.Th matched to its target. The download holds one file "
            "per sample, one folder per group, and a table of targets and measurements.")
        c = st.columns(4)
        n_groups = c[0].number_input("Groups", 1, 6, 2, key="br_ngroups")
        side = c[1].select_slider("Cube size (voxels)", [32, 48, 64, 96, 128], 64, key="br_side")
        voxel = c[2].number_input("Voxel size (µm)", 5.0, 200.0, 39.0, 1.0, key="br_voxel")
        seed = c[3].number_input("Seed", 0, 10 ** 6, 1, key="br_seed")
        c = st.columns(4)
        sampling = c[0].radio("Values within a range", ["random", "even"], horizontal=True,
                              key="br_sampling",
                              help="Random: uniform draws. Even: spread evenly from low to high.")
        grey = c[1].checkbox("Also simulated micro-CT greyscale", value=False, key="br_grey")
        fmt_opts = {"nifti": "NIfTI", "tiff": "TIFF", "npy": "NumPy"}
        from trabecular.export import available_formats
        fmts = [k for k in fmt_opts if k in available_formats()]
        fmt = c[2].selectbox("File format", fmts, format_func=fmt_opts.get, key="br_fmt")

        defaults = [("low_bvtv", (0.20, 0.28), (140, 180), (1.0, 1.0), 0.0),
                    ("high_bvtv", (0.36, 0.45), (190, 230), (1.0, 1.0), 0.0),
                    ("vertebral", (0.38, 0.44), (195, 220), (2.0, 2.0), 0.15),
                    ("isotropic", (0.30, 0.40), (170, 210), (1.0, 1.0), 0.0)]
        groups = []
        for gi in range(int(n_groups)):
            d = defaults[gi % len(defaults)]
            with st.expander(f"Group {gi + 1}", expanded=gi < 2):
                g = st.columns([1.2, 0.7, 1.4, 1.4, 1.2, 1])
                name = g[0].text_input("Name", d[0] if gi < len(defaults) else f"group_{gi + 1}",
                                       key=f"br_g{gi}_name").strip().replace("/", "_") or f"group_{gi + 1}"
                n = g[1].number_input("Samples", 1, 200, 10, key=f"br_g{gi}_n")
                bv = g[2].slider("BV/TV", 0.08, 0.60, d[1], 0.01, key=f"br_g{gi}_bv")
                th = g[3].slider("Tb.Th (µm)", 60, 400, d[2], 5, key=f"br_g{gi}_th")
                an = g[4].slider("Anisotropy (Z)", 1.0, 3.0, d[3], 0.1, key=f"br_g{gi}_an",
                                 help="Stretch along Z. About 2 matches the vertebral bone "
                                      "used in the generator benchmark.")
                pf = g[5].slider("Perforation", 0.0, 0.4, d[4], 0.05, key=f"br_g{gi}_pf",
                                 help="Holes punched in the walls (plates become rods and gain "
                                      "connections). 0.15 with anisotropy 2 came closest to "
                                      "real vertebral bone in the benchmark.")
                groups.append(D.Group(name=name, n=int(n), bvtv=bv, tbth_um=th, aniso=an,
                                      perforation=pf, sampling=sampling))
        names = [g.name for g in groups]
        if len(set(names)) < len(names):
            st.error("Give each group a different name.")
        total = sum(g.n for g in groups)
        est = total * 1.7 * (side / 48) ** 3
        st.caption(f"{total} samples of {side}³ voxels; about {max(1, round(est))} s.")
        st.info(
            "**Browser (beta) limits.** To keep the hosted app responsive, this page builds up to "
            "200 samples per group, with cubes up to 128³ voxels. For larger datasets, run "
            "[`scripts/make_dataset.py`](https://github.com/BellaZZ23/bridge/blob/main/scripts/make_dataset.py) "
            "on your own machine or a cluster: it uses the same generator, writes one file per sample "
            "and can be resumed. The reduction and encoding on this page are the functions in "
            "`trabecular/bridge.py`, so results are the same either way.")
        spec = D.DatasetSpec(groups=groups, shape_zyx=(side, side, side), voxel_um=float(voxel),
                             seed=int(seed), greyscale=grey)
        if st.button("Generate datasets", type="primary", key="br_generate",
                     disabled=len(set(names)) < len(names)):
            bar = st.progress(0.0, text="Generating...")
            try:
                samples = D.generate_dataset(
                    spec, progress=lambda i, n: bar.progress(i / n, text=f"Sample {i} of {n}"))
            except Exception as exc:                   # noqa: BLE001
                st.error(f"Generation stopped: {exc}")
            else:
                ss["bridge_samples"] = samples
                ss["bridge_spec"] = spec.to_dict()
                ss["bridge_kind"] = "synthetic"
                ss.pop("bridge_reduced", None)
                track("bridge_dataset", n=len(samples), groups=len(groups))
            bar.empty()

    elif src.startswith("Cubes of the loaded scan"):
        mask = ss.get("real_bone_mask_trabecular")
        if mask is None:
            mask = ss.get("real_bone_mask")
        if mask is None:
            st.info("Load and segment a scan in the **Data loader** first.")
        else:
            vox = float(ss.get("real_voxel_um") or 39.0)
            c = st.columns(3)
            cube = c[0].select_slider("Cube size (voxels)", [24, 32, 48, 64, 96], 48, key="br_rcube")
            minf = c[1].slider("Skip cubes with less bone than", 0.0, 0.5, 0.05, 0.01, key="br_rmin")
            label = c[2].text_input("Group name", "scan", key="br_rlabel")
            cubes = B.cut_cubes(mask, cube, max_cubes=300, min_fraction=minf)
            st.caption(f"{len(cubes)} cubes of {cube}³ voxels from a {' × '.join(map(str, mask.shape[::-1]))} mask.")
            if st.button("Use these cubes", type="primary", key="br_use_scan", disabled=not cubes):
                bar = st.progress(0.0, text="Measuring...")
                samples = []
                for i, (o, cmask) in enumerate(cubes):
                    s = {"group": label, "index": i, "seed": None, "origin_zyx": list(o),
                         "mask": (cmask > 0).astype(np.uint8), "voxel_um": vox,
                         "bvtv": float((cmask > 0).mean())}
                    s["morphometrics"] = B.morphometric_features(s["mask"], vox)
                    samples.append(s)
                    bar.progress((i + 1) / len(cubes), text=f"Cube {i + 1} of {len(cubes)}")
                bar.empty()
                ss["bridge_samples"] = samples
                ss["bridge_spec"] = {"source": "loaded scan", "cube": cube, "min_bone": minf}
                ss["bridge_kind"] = "scan"
                ss.pop("bridge_reduced", None)

    else:
        fields = {}
        if ss.get("strain_volume_3d") is not None:
            fields[ss.get("strain_label_3d", "Strain field")] = np.asarray(ss["strain_volume_3d"], np.float32)
        dvc = ss.get("dvc_result")
        if isinstance(dvc, dict) and dvc.get("dense_u") is not None:
            fields["DVC displacement magnitude"] = np.sqrt(np.sum(dvc["dense_u"].astype(np.float32) ** 2, axis=0))
        if not fields:
            st.info("Run the **FE solver** or the **DVC** page first; their strain or displacement "
                    "fields are cut into cubes here and treated like greyscale images.")
        else:
            c = st.columns(3)
            which = c[0].selectbox("Field", list(fields), key="br_field")
            vol = fields[which]
            cube = c[1].select_slider("Cube size (voxels)", [8, 12, 16, 24, 32, 48], 16, key="br_fcube")
            label = c[2].text_input("Group name", "strain", key="br_flabel")
            cubes = B.cut_cubes(vol, cube, max_cubes=500)
            st.caption(f"{len(cubes)} cubes of {cube}³ voxels.")
            if st.button("Use these cubes", type="primary", key="br_use_field", disabled=len(cubes) < 2):
                ss["bridge_samples"] = [{"group": label, "index": i, "origin_zyx": list(o),
                                         "field": c_.astype(np.float32), "voxel_um": None}
                                        for i, (o, c_) in enumerate(cubes)]
                ss["bridge_spec"] = {"source": which, "cube": cube}
                ss["bridge_kind"] = "field"
                ss.pop("bridge_reduced", None)

    samples = ss.get("bridge_samples")
    if samples:
        st.divider()
        groups_present = list(dict.fromkeys(s["group"] for s in samples))
        st.markdown(f"**Current dataset:** {len(samples)} samples in {len(groups_present)} "
                    f"group(s): {', '.join(groups_present)}.")
        if ss.get("bridge_kind") in ("synthetic", "scan"):
            header, rows = D.table(samples) if ss.get("bridge_kind") == "synthetic" else (None, None)
            if header:
                import pandas as pd
                df = pd.DataFrame(rows, columns=header)
                show = ["sample", "group", "bvtv_target", "bvtv", "tbth_target_um", "tbth_um", "aniso_ratio"]
                st.dataframe(df[show + [c for c in df.columns if c.startswith("m_")][:6]],
                             hide_index=True, use_container_width=True, height=240)
            k = min(len(samples), 6)
            fig, ax = plt.subplots(1, k, figsize=(2.1 * k, 2.2))
            ax = np.atleast_1d(ax)
            picks = np.linspace(0, len(samples) - 1, k).astype(int)
            for a, i in zip(ax, picks):
                m = samples[i]["mask"]
                a.imshow(m[:, m.shape[1] // 2, :], cmap="gray", origin="lower")
                a.set_title(f"{samples[i]['group']} {samples[i]['index']}", fontsize=8)
                a.axis("off")
            fig.suptitle("Vertical (XZ) slices", fontsize=9)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            if ss.get("bridge_kind") == "synthetic":
                from trabecular.export import available_formats
                fmt = ss.get("br_fmt") or "npy"
                if fmt not in available_formats():
                    fmt = "npy"
                if st.button("Prepare dataset download (one file per sample)", key="br_prep_ds"):
                    with st.spinner("Writing files..."):
                        ss["_bridge_ds_zip"] = D.dataset_bundle(samples, ss.get("bridge_spec"), fmt,
                                                                _app_version())
                if ss.get("_bridge_ds_zip"):
                    st.download_button("Download datasets (ZIP)", ss["_bridge_ds_zip"],
                                       file_name="trabecular_datasets.zip", mime="application/zip",
                                       key="br_dl_ds")


# ══════════════════════════════════════════════════════════════
# 2. REDUCE
# ══════════════════════════════════════════════════════════════
def _feature_matrix(samples, kind, size):
    if kind == "morph":
        names = [k for k in B.MORPH_FEATURES if all(k in (s.get("morphometrics") or {}) for s in samples)]
        X = np.array([[s["morphometrics"][k] for k in names] for s in samples], float)
        return X, names
    vols = [s["field"] if s.get("field") is not None else
            (s.get("greyscale") if s.get("greyscale") is not None else s["mask"]) for s in samples]
    X = np.stack([B.image_features(v, size) for v in vols])
    return X, [f"v{i}" for i in range(X.shape[1])]


with tab_reduce:
    samples = ss.get("bridge_samples")
    if not samples:
        st.info("Build a dataset in **1 · Datasets** first.")
    else:
        has_morph = all(s.get("morphometrics") for s in samples)
        kinds = (["morph"] if has_morph else []) + ["image"]
        labels = {"morph": "Morphometrics (architecture measures)",
                  "image": "Image (volume at low resolution)"}
        c = st.columns(4)
        kind = c[0].selectbox("Features", kinds, format_func=labels.get, key="br_kind")
        size = 12
        if kind == "image":
            size = c[0].select_slider("Image grid", [6, 8, 12, 16], 12, key="br_size",
                                      help="Each sample is resampled to this many voxels a side.")
        reducers = B.available_reducers()
        method = c[1].selectbox("Method", list(reducers), format_func=reducers.get, key="br_method",
                                help="PCA is linear and its components can be applied to new samples. "
                                     "UMAP keeps neighbourhoods; in the published study it was the "
                                     "reducer that kept quantum and classical accuracy level.")
        X, names = _feature_matrix(samples, kind, size)
        max_c = int(max(1, min(8, X.shape[1], len(samples) - 1)))
        if method == "tsne":
            max_c = min(max_c, 3)
        ncomp = c[2].slider("Components (qubits for angle encoding)", 1, max(2, max_c),
                            min(4, max_c), key="br_ncomp", disabled=max_c < 2)
        color_opts = ["group"] + (["BV/TV", "Tb.Th"] if has_morph else [])
        colour = c[3].selectbox("Colour by", color_opts, key="br_colour")

        if st.button("Reduce", type="primary", key="br_reduce"):
            with st.spinner("Reducing..."):
                try:
                    Z, info = B.reduce(X, method, int(ncomp), seed=0)
                except Exception as exc:              # noqa: BLE001
                    st.error(f"Reduction failed: {exc}")
                else:
                    ss["bridge_reduced"] = {"Z": Z, "info": info, "X": X, "names": names,
                                            "kind": kind, "size": size}
                    track("bridge_reduce", method=method, n=int(ncomp), kind=kind)

        red = ss.get("bridge_reduced")
        if red:
            Z, info = red["Z"], red["info"]
            groups = [s["group"] for s in samples]
            gl = list(dict.fromkeys(groups))
            fig, ax = plt.subplots(1, 2, figsize=(11, 4))
            if Z.shape[1] >= 2:
                if colour == "group":
                    for k, g in enumerate(gl):
                        idx = [i for i, x in enumerate(groups) if x == g]
                        ax[0].scatter(Z[idx, 0], Z[idx, 1], s=22, color=COLORS[k % len(COLORS)], label=g)
                    ax[0].legend(fontsize=8)
                else:
                    key = "BVTV" if colour == "BV/TV" else "TbTh_um"
                    vals = [s["morphometrics"][key] for s in samples]
                    sc = ax[0].scatter(Z[:, 0], Z[:, 1], c=vals, cmap="viridis", s=22)
                    fig.colorbar(sc, ax=ax[0], label=colour)
                ax[0].set_xlabel("component 1")
                ax[0].set_ylabel("component 2")
            else:
                ax[0].hist([Z[[i for i, x in enumerate(groups) if x == g], 0] for g in gl], label=gl, bins=20)
                ax[0].legend(fontsize=8)
                ax[0].set_xlabel("component 1")
            ax[0].set_title(f"{info['method'].upper()}: first two components")
            if info["method"] == "pca":
                ev = np.asarray(info["explained_variance_ratio_all"])[:min(10, len(info["explained_variance_ratio_all"]))]
                ax[1].bar(np.arange(1, len(ev) + 1), ev * 100, color="#1D5C8C")
                ax[1].plot(np.arange(1, len(ev) + 1), np.cumsum(ev) * 100, "o-", color="#E0662E",
                           label="cumulative")
                ax[1].axvline(info["n_components"] + 0.5, color="#94A3B8", ls="--")
                ax[1].set_xlabel("component")
                ax[1].set_ylabel("variance explained (%)")
                ax[1].legend(fontsize=8)
                ax[1].set_title(f"{sum(info['explained_variance_ratio']) * 100:.0f}% of the variance "
                                f"in {info['n_components']} components")
            else:
                ax[1].axis("off")
                ax[1].text(0.02, 0.6, "Non-linear methods have no explained variance\n"
                           "or components to apply to new samples; reduce new\n"
                           "samples together with these ones.", fontsize=9)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            if info["method"] == "pca" and red["kind"] == "morph":
                import pandas as pd
                load = pd.DataFrame(np.asarray(info["components"]).T,
                                    index=[B.MORPH_LABELS.get(n, n) for n in red["names"]],
                                    columns=[f"PC{i + 1}" for i in range(info["n_components"])])
                st.markdown("**Loadings:** how much each measure contributes to each component.")
                st.dataframe(load.style.format("{:+.2f}").background_gradient(cmap="RdBu_r", vmin=-1, vmax=1),
                             use_container_width=True)

            # ── Going back from reduced data ──
            with st.expander("Go back from reduced data to the sample"):
                st.markdown(
                    "An end-to-end pipeline must also go backwards: from a reduced point to the "
                    "data it stands for. PCA can be inverted directly (exact up to the components "
                    "left out); UMAP and t-SNE cannot, so the stored sample nearest to the point is "
                    "shown instead.")
                ids = [f"{s['group']} {s.get('index', i)}" for i, s in enumerate(samples)]
                pick = ids.index(st.selectbox("Sample", ids, key="br_inv_pick"))
                if info["method"] == "pca":
                    xr = B.inverse_pca(Z[pick], info)[0]
                    x0 = red["X"][pick]
                    if red["kind"] == "image":
                        n = int(round(len(x0) ** (1 / 3)))
                        fig, ax = plt.subplots(1, 3, figsize=(10, 3.2))
                        a0, a1 = x0.reshape(n, n, n), xr.reshape(n, n, n)
                        vmin, vmax = float(a0.min()), float(a0.max())
                        ax[0].imshow(a0[:, n // 2, :], cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
                        ax[0].set_title("Features (low-resolution image)")
                        ax[1].imshow(a1[:, n // 2, :], cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
                        ax[1].set_title(f"Rebuilt from {info['n_components']} components")
                        curve = B.reconstruction_curve(red["X"])
                        ax[2].plot(list(curve), [v * 100 for v in curve.values()], "o-", color="#1D5C8C")
                        ax[2].set_xscale("log", base=2)
                        ax[2].set_xlabel("components kept")
                        ax[2].set_ylabel("reconstruction error (%)")
                        for a_ in ax[:2]:
                            a_.axis("off")
                        fig.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)
                    else:
                        import pandas as pd
                        st.dataframe(pd.DataFrame({"measure": [B.MORPH_LABELS.get(n, n) for n in red["names"]],
                                                   "original": x0, "rebuilt": xr}).style.format(
                                                       {"original": "{:.4g}", "rebuilt": "{:.4g}"}),
                                     hide_index=True, use_container_width=True)
                    err = float(np.linalg.norm(xr - red["X"][pick]) / (np.linalg.norm(red["X"][pick] - red["X"].mean(0)) or 1))
                    st.caption(f"Relative error of the rebuilt features: {err * 100:.1f}%.")
                else:
                    j = B.nearest_sample(np.delete(Z, pick, axis=0), Z[pick])
                    j = j + (j >= pick)
                    st.caption(f"{info['method'].upper()} has no exact inverse. The point maps back to its own "
                               f"stored sample ({ids[pick]}); its nearest neighbour in reduced space is {ids[j]}.")
                s_ = samples[pick]
                vol = s_.get("field") if s_.get("field") is not None else s_.get("mask")
                if vol is not None:
                    fig, ax = plt.subplots(figsize=(3, 3))
                    ax.imshow(np.asarray(vol)[:, np.asarray(vol).shape[1] // 2, :], cmap="gray", origin="lower")
                    ax.set_title("Original sample (XZ)", fontsize=9)
                    ax.axis("off")
                    st.pyplot(fig)
                    plt.close(fig)


# ══════════════════════════════════════════════════════════════
# 3. EXPORT
# ══════════════════════════════════════════════════════════════
with tab_export:
    red = ss.get("bridge_reduced")
    samples = ss.get("bridge_samples")
    if not red or not samples:
        st.info("Reduce a dataset in **2 · Reduce** first.")
    else:
        scheme = st.radio("Encoding", list(B.ENCODINGS), format_func=B.ENCODINGS.get, key="br_scheme")
        Z = red["Z"]
        E, einfo = B.encode(Z, scheme)
        metric_row([(str(len(samples)), "Samples", ""),
                    (str(Z.shape[1]), "Components", ""),
                    (str(einfo["qubits"]), "Qubits", ""),
                    (str(len(set(s["group"] for s in samples))), "Groups (classes)", "")])
        st.caption(einfo["note"] + ". Amplitude encoding needs fewer qubits but a deeper "
                   "state-preparation circuit; angle encoding is shallow and is what most "
                   "quantum-kernel studies use.")
        import pandas as pd
        ids = [D.sample_id(s) if s.get("index") is not None else str(i) for i, s in enumerate(samples)]
        prev = pd.DataFrame(E[:8], columns=[f"q{j}" for j in range(E.shape[1])])
        prev.insert(0, "group", [s["group"] for s in samples[:8]])
        prev.insert(0, "sample", ids[:8])
        st.dataframe(prev, hide_index=True, use_container_width=True)
        if st.button("Prepare the encoded download", type="primary", key="br_prep_q"):
            ss["_bridge_q_zip"] = B.bridge_bundle(
                ids, [s["group"] for s in samples], red["X"], red["names"], Z, red["info"], E, einfo,
                meta=ss.get("bridge_spec"), app_version=_app_version())
            ss["bridge_encoded"] = {"E": E, "info": einfo}
            track("bridge_export", scheme=scheme, qubits=einfo["qubits"])
        if ss.get("_bridge_q_zip"):
            st.download_button("Download reduced, encoded data (ZIP)", ss["_bridge_q_zip"],
                               file_name="trabecular_encoded.zip", mime="application/zip",
                               key="br_dl_q")
            st.caption("Contents: features.csv, reduced.csv/.npy, encoded.csv/.npy, labels.csv, "
                       "manifest.json (standardisation, PCA components, encoding ranges), "
                       "loader_qiskit.py, loader_pennylane.py.")


# ══════════════════════════════════════════════════════════════
# 4. PREPRINT RESULTS
# ══════════════════════════════════════════════════════════════
PREPRINT_URL = ""          # set to the bioRxiv link of the quantum-kernel preprint
with tab_pub:
    st.markdown("#### Quantum-kernel classification of trabecular bone (preprint)")
    st.markdown(
        "The step after this page was tested in a preprint: image-texture features of trabecular "
        "bone were reduced to eight components, encoded with a ZZ feature map on eight qubits and "
        "classified with a quantum-kernel support vector machine, against the same classifier "
        "with a classical kernel.")
    metric_row([("−0.030", "Accuracy difference, quantum vs classical kernel (UMAP)", ""),
                ("p = 0.123", "Difference not significant (independent validation)", ""),
                ("9–12 points", "Accuracy lost by the quantum kernel with linear reducers", "")])
    st.markdown(
        "The choice of reduction decides whether the quantum kernel keeps up: with UMAP, quantum "
        "and classical accuracy were level, while with linear methods (PCA, random projection) "
        "the quantum kernel lost 9 to 12 points of accuracy. This is why the page offers UMAP "
        "next to PCA, and why the export keeps the reduction settings with the data.")
    if PREPRINT_URL:
        st.markdown(f"[Read the preprint]({PREPRINT_URL})")
    else:
        st.caption("Source: Florez et al., preprint on bioRxiv (link to follow).")
