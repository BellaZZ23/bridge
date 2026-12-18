"""
Page: Digital volume correlation (DVC)
======================================
Measures displacement and strain between a reference and a deformed scan.

Two modes:
  * Known deformation test: a field is imposed on a volume, the DVC has to
    recover it, and the error is reported.
  * Two scans: a reference and a deformed scan of the same specimen.

The computation is in trabecular/dvc_workflow.py (no Streamlit); this page
only collects the inputs and shows the results.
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

from trabecular import dvc_workflow as W  # noqa: E402
from trabecular.benchmark import COMPONENTS_E  # noqa: E402

st.set_page_config(page_title="DVC", page_icon=":material/biotech:", layout="wide")
from ui_style import inject_css, metric_row, page_header, qic_pipeline_sidebar, track  # noqa: E402

inject_css()
qic_pipeline_sidebar()
page_header(
    title="Digital volume correlation",
    subtitle="Displacement and strain between a reference and a deformed scan, "
             "with a known-deformation test to check the measurement.",
    label="Stage 4 · Measure",
)

ss = st.session_state
MAX_SIDE = 160                     # larger volumes are centre-cropped for speed
SECONDS_PER_BLOCK = 0.03           # measured on a two-core machine, block 24

MODE_KNOWN = "Known deformation test"
MODE_PAIR = "Two scans"

# ══════════════════════════════════════════════════════════════
# SIDEBAR: mode and settings
# ══════════════════════════════════════════════════════════════
st.sidebar.header("DVC")
mode = st.sidebar.radio(
    "Mode", [MODE_KNOWN, MODE_PAIR], key="dvc_mode",
    help="Known deformation: the app deforms a volume by a field it chooses and checks that the "
         "DVC recovers it. Two scans: measure the deformation between your own scans.")
with st.sidebar.expander("Correlation settings", expanded=False):
    block = st.select_slider("Block size (voxels)", options=[16, 24, 32, 48], value=24,
                             key="dvc_block",
                             help="Side of each sub-volume matched between the scans. Larger "
                                  "blocks carry more texture and give smaller errors, but a "
                                  "coarser map.")
    step_opts = sorted({max(4, block // 4), block // 2, block})
    step = st.select_slider("Spacing between blocks (voxels)", options=step_opts,
                            value=block // 2, key=f"dvc_step_{block}",
                            help="Distance between block centres. Half the block size "
                                 "(50% overlap) is usual.")
    refine = st.checkbox("Sub-voxel refinement", value=True, key="dvc_refine",
                         help="Gauss-Newton steps after the phase correlation. Removes the "
                              "bias of phase correlation towards whole and half voxels.")
    equalise = st.checkbox("Even out brightness", value=True, key="dvc_equalise",
                           help="Removes slow changes of brightness and contrast across the scan "
                                "(beam hardening, bright edges) before matching. Uneven contrast "
                                "biases strain towards the brighter side; on a neutron concrete "
                                "scan it over-estimated in-plane strain by 3.5%.")
    reject = st.checkbox("Replace outliers", value=True, key="dvc_reject",
                         help="Normalised median test (Westerweel and Scarano 2005): a vector "
                              "far from its neighbours is replaced by their median.")


def _centre_crop(vol, max_side=MAX_SIDE):
    sl = tuple(slice(max(0, (n - max_side) // 2), max(0, (n - max_side) // 2) + min(n, max_side))
               for n in vol.shape)
    return sl, any(n > max_side for n in vol.shape)


def _session_volumes():
    """Volumes in the session that can be deformed: label -> (grey, mask, voxel_um)."""
    out = {}
    vol = ss.get("bone_volume")
    if isinstance(vol, dict) and vol.get("bone_mask") is not None:
        mask = np.asarray(vol["bone_mask"]).astype(np.uint8)
        gray = ss.get("pipeline_gray")
        out["Generated volume"] = (gray if gray is not None and np.shape(gray) == mask.shape else None,
                                   mask, float(vol.get("voxel_um") or 39.0))
    real = ss.get("real_volume")
    if real is not None and np.ndim(real) == 3:
        rmask = ss.get("real_bone_mask")
        rmask = rmask if rmask is not None and np.shape(rmask) == np.shape(real) else None
        out["Loaded scan"] = (real, rmask, float(ss.get("real_voxel_um") or 0) or None)
    return out


@st.cache_data(show_spinner=False)
def _demo_volume(seed: int = 7):
    from step3_generator_fe_coupling import generate_bone_volume
    vol = generate_bone_volume(nx=96, ny=96, nz=64, target_bvtv=0.30, seed=seed, verbose=False)
    return np.asarray(vol["bone_mask"]).astype(np.uint8), float(vol.get("voxel_um", 39.0))


@st.cache_data(show_spinner=False)
def _grey_of(mask: np.ndarray, seed: int = 0):
    from step3_generator_fe_coupling import generate_grayscale
    return np.asarray(generate_grayscale(mask, seed=seed), dtype=np.float32)


# ══════════════════════════════════════════════════════════════
# INPUTS
# ══════════════════════════════════════════════════════════════
ref = defd = mask = u_true = None
voxel_um = None
source_label = ""
cropped = False
whole_session_volume = False
fe_info = None

if mode == MODE_KNOWN:
    st.markdown(
        "The app deforms a volume by a displacement field it knows exactly, runs the DVC on the "
        "pair and reports how far the measured field is from the imposed one. Use it to choose "
        "block settings and to see the accuracy you can expect before measuring your own scans.")
    sources = _session_volumes()
    names = list(sources) + ["Demo volume (generated here)"]
    c1, c2 = st.columns(2)
    with c1:
        source_label = st.selectbox("Volume to deform", names, key="dvc_known_source")
        field = st.selectbox("Imposed field", list(W.FIELDS), format_func=W.FIELDS.get,
                             key="dvc_field",
                             help="Translation and uniform strain have an exact answer; the "
                                  "smooth random field tests how well the map follows "
                                  "variation; the micro-FE solution is a realistic "
                                  "deformation of the bone itself (slower).")
    with c2:
        if field == "translation":
            t = st.columns(3)
            tz = t[0].number_input("Z (voxels)", -5.0, 5.0, 0.4, 0.1, key="dvc_tz")
            ty = t[1].number_input("Y (voxels)", -5.0, 5.0, 1.3, 0.1, key="dvc_ty")
            tx = t[2].number_input("X (voxels)", -5.0, 5.0, -2.2, 0.1, key="dvc_tx")
            params = dict(translation=(tz, ty, tx))
        elif field == "uniform_strain":
            axis = st.radio("Axis", ["Z", "Y", "X"], horizontal=True, key="dvc_axis")
            strain_pct = st.slider("Strain (%)", -5.0, 5.0, -2.0, 0.1, key="dvc_strain",
                                   help="Negative is compression.")
            params = dict(axis="ZYX".index(axis), strain=strain_pct / 100.0)
        elif field == "smooth_random":
            amp = st.slider("Largest displacement (voxels)", 0.5, 5.0, 2.0, 0.5, key="dvc_amp")
            sig = st.slider("Smoothness (voxels)", 4.0, 24.0, 12.0, 1.0, key="dvc_sigma",
                            help="Length over which the field changes. Fields that change "
                                 "faster than the block size cannot be followed.")
            params = dict(amplitude=amp, sigma=sig)
        else:
            fe_strain = st.slider("Applied compression (%)", 0.5, 5.0, 2.0, 0.5, key="dvc_fe_strain")
            amplify = st.slider("Magnify displacement (x)", 1.0, 10.0, 5.0, 1.0, key="dvc_fe_amp",
                                help="Physiological displacements are well below a voxel; "
                                     "magnifying keeps the shape of the field and makes the "
                                     "test meaningful.")
            params = dict(applied_strain=fe_strain / 100.0, amplify=amplify)

    if source_label in sources:
        gray, mask, voxel_um = sources[source_label]
        if gray is None:
            gray = _grey_of(mask)
    else:
        mask, voxel_um = _demo_volume()
        gray = _grey_of(mask)
    sl, cropped = _centre_crop(np.asarray(gray))
    ref = np.asarray(gray, dtype=np.float32)[sl]
    mask = None if mask is None else np.asarray(mask)[sl]
    whole_session_volume = source_label in sources and not cropped
    if field == "fe" and mask is None:
        st.warning("The micro-FE field needs a bone mask. Segment the scan in the Data loader "
                   "or choose another field.")
        ref = None

elif mode == MODE_PAIR:
    st.markdown(
        "Measure the deformation between a reference scan and a deformed scan of the same "
        "specimen. The scans must have the same size and be roughly aligned; large rigid "
        "motions should be removed first (Data loader, Image registration).")
    from trabecular.volume_io import UPLOAD_TYPES, cap_factor, block_mean, read_any

    def _pick(title, session_options, key):
        options = list(session_options) + ["Upload"]
        choice = st.selectbox(title, options, key=f"{key}_choice")
        if choice != "Upload":
            return session_options[choice], None, choice
        files = st.file_uploader(f"{title}: TIFF, DICOM, NIfTI, NumPy or ZIP", type=UPLOAD_TYPES,
                                 accept_multiple_files=True, key=f"{key}_files")
        if not files:
            return None, None, ""
        try:
            vol, vox = read_any(files)
        except Exception as exc:                       # noqa: BLE001
            st.error(f"Could not read that upload: {exc}")
            return None, None, ""
        return vol, vox, files[0].name

    c1, c2 = st.columns(2)
    ref_opts, def_opts = {}, {}
    if ss.get("real_volume") is not None:
        ref_opts["Loaded scan"] = ss["real_volume"]
    for k, lab in (("registered_volume", "Registered moving scan"), ("d2im_moving", "D²IM moving scan")):
        if ss.get(k) is not None:
            def_opts[lab] = ss[k]
    with c1:
        r_vol, r_vox, r_name = _pick("Reference scan", ref_opts, "dvc_ref")
    with c2:
        d_vol, d_vox, d_name = _pick("Deformed scan", def_opts, "dvc_def")
    vox_default = float(r_vox or d_vox or ss.get("real_voxel_um") or 20.0)
    voxel_um = st.number_input("Voxel size (µm)", 0.1, 1000.0, vox_default, 0.1,
                               key="dvc_pair_voxel",
                               help="Used to report displacements in µm. Read from the DICOM "
                                    "header when it holds a real value.")
    if r_vol is not None and d_vol is not None:
        r_vol, d_vol = np.asarray(r_vol), np.asarray(d_vol)
        try:
            W.check_pair(r_vol, d_vol, 16)
        except ValueError as exc:
            st.error(str(exc))
        else:
            f = cap_factor(r_vol.shape)
            if f > 1:
                r_vol, d_vol = block_mean(r_vol, f), block_mean(d_vol, f)
                voxel_um = voxel_um * f
                st.info(f"The scans were binned by {f} in each direction to keep the run "
                        f"interactive; voxel size is now {voxel_um:.1f} µm.")
            ref = r_vol.astype(np.float32)
            defd = d_vol.astype(np.float32)
            source_label = f"{r_name} → {d_name}"
            rmask = ss.get("real_bone_mask")
            if r_name == "Loaded scan" and rmask is not None and np.shape(rmask) == ref.shape:
                mask = np.asarray(rmask)
                whole_session_volume = True

if ref is not None:
    if cropped:
        st.caption(f"The volume is larger than {MAX_SIDE} voxels on a side, so its central "
                   f"{' × '.join(str(n) for n in ref.shape[::-1])} voxels are used.")
    shape = ref.shape
    nb = W.n_blocks(shape, block, step)
    if nb == 0:
        st.error(f"The volume {shape[::-1]} is too small for {block}-voxel blocks. "
                 "Choose a smaller block in Correlation settings.")
        ref = None
    else:
        est = nb * SECONDS_PER_BLOCK * (block / 24) ** 3 * (1.0 if refine else 0.4)
        st.caption(f"{nb} blocks on a {' × '.join(str(n) for n in W.grid_shape(shape, block, step)[::-1])} "
                   f"grid (X × Y × Z); about {max(1, round(est))} s.")

run = st.button("Run DVC", type="primary", disabled=ref is None, key="dvc_run")

if run and ref is not None:
    with st.spinner("Correlating..."):
        try:
            if mode == MODE_KNOWN:
                if field == "fe":
                    u_true, fe = W.fe_field(mask, voxel_um or 39.0, **params)
                    fe_info = {"apparent_modulus_MPa": float(fe.get("apparent_modulus", np.nan)),
                               "binning": int(fe.get("binning", 1)),
                               "applied_strain": params["applied_strain"],
                               "magnified": params["amplify"]}
                else:
                    u_true = W.imposed_field(field, ref.shape, **params)
                defd = W.deform(ref, u_true)
            res = W.analyse(ref, defd, block=block, step=step,
                            mask=mask if (mask is not None and mode == MODE_KNOWN and field == "fe") else None,
                            refine=refine, reject_outliers=reject, voxel_um=voxel_um, u_true=u_true,
                            equalise=equalise)
        except Exception as exc:                       # noqa: BLE001
            st.error(f"The DVC did not run: {exc}")
            res = None
    if res is not None:
        res.update({
            "mode": mode, "source": source_label, "voxel_um": voxel_um,
            "field": W.FIELDS.get(field) if mode == MODE_KNOWN else None,
            "field_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()}
                            if mode == MODE_KNOWN else None,
            "u_true": None if u_true is None else np.asarray(u_true, np.float32),
            "fe": fe_info,
            "reference": np.asarray(ref, np.float32),
            "deformed": np.asarray(defd, np.float32),
            "whole_session_volume": whole_session_volume,
        })
        ss["dvc_result"] = res
        track("dvc_run", mode=mode, blocks=res["summary"]["blocks_total"])


# ══════════════════════════════════════════════════════════════
# RESULTS
# ══════════════════════════════════════════════════════════════
res = ss.get("dvc_result")
if res is None:
    st.info("Choose the inputs and press **Run DVC**. With nothing loaded, the known-deformation "
            "test uses a demo volume.")
else:
    s = res["summary"]
    vox = res.get("voxel_um")
    st.divider()
    st.subheader("Results")
    st.caption(f"{res['mode']} · {res['source']}" + (f" · {res['field']}" if res.get("field") else ""))

    def _um(v):
        return f"{v * vox:.1f} µm" if (vox and v is not None) else "–"

    tiles = [(f"{s['blocks_matched']} / {s['blocks_total']}", "Blocks matched", ""),
             (f"{s['mean_magnitude_vox']:.2f} vox" if s.get("mean_magnitude_vox") is not None else "–",
              "Mean displacement", ""),
             (f"{s['seconds']:.0f} s", "Run time", "")]
    if s.get("rmse_vox") is not None:
        tiles = [(f"{s['rmse_vox']:.3f} vox", "Error (RMS)", ""),
                 (_um(s["rmse_vox"]), "Error (RMS)", ""),
                 (f"{s['true_rms_vox']:.2f} vox", "Imposed field (RMS)", "")] + tiles[:1]
    metric_row(tiles)
    if s.get("rmse_vox") is not None:
        rel = s["rmse_vox"] / s["true_rms_vox"] if s.get("true_rms_vox") else None
        st.caption(
            f"Errors at the block centres: median {s['median_error_vox']:.3f} voxel, "
            f"95th percentile {s['p95_error_vox']:.3f} voxel"
            + (f", {rel * 100:.0f}% of the imposed field" if rel is not None else "") + ". "
            "A rigid translation is usually recovered to a few hundredths of a voxel; "
            "fields that vary inside a block are smoothed.")
    if res.get("fe"):
        st.caption(f"Micro-FE field: {res['fe']['applied_strain'] * 100:.1f}% compression, "
                   f"magnified {res['fe']['magnified']:.0f}x; apparent modulus "
                   f"{res['fe']['apparent_modulus_MPa']:.0f} MPa"
                   + (f"; solved on a copy binned by {res['fe']['binning']} and interpolated "
                      "back to the full grid, to save memory." if res['fe'].get('binning', 1) > 1 else "."))

    axes, U = res["axes"], res["u"]
    nz = U.shape[1]
    tabs = st.tabs(["Displacement", "Strain", "Accuracy" if res.get("u_true") is not None else "Distributions"])

    with tabs[0]:
        k = st.slider("Block layer (Z)", 0, max(0, nz - 1), nz // 2, key="dvc_layer") if nz > 1 else 0
        z = int(round(axes[0][k]))
        refimg = res["reference"][min(max(z, 0), res["reference"].shape[0] - 1)]
        Y, X = np.meshgrid(axes[1], axes[2], indexing="ij")
        uy, ux, uz = U[1][k], U[2][k], U[0][k]
        fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
        ax[0].imshow(refimg, cmap="gray")
        ax[0].quiver(X, Y, ux, uy, color="#E0662E", angles="xy", scale_units="xy",
                     scale=max(0.05, float(np.nanmax(np.hypot(ux, uy))) / (0.8 * res["step"]))
                     if np.isfinite(np.hypot(ux, uy)).any() else 1.0)
        ax[0].set_title(f"In-plane displacement at Z = {z} (arrows scaled)")
        ax[0].axis("off")
        mag = np.sqrt(ux ** 2 + uy ** 2 + uz ** 2) * (vox or 1.0)
        ext = [axes[2][0] - res["step"] / 2, axes[2][-1] + res["step"] / 2,
               axes[1][-1] + res["step"] / 2, axes[1][0] - res["step"] / 2]
        im = ax[1].imshow(mag, cmap="viridis", extent=ext)
        ax[1].set_title("Displacement magnitude")
        ax[1].set_xlabel("X (voxels)")
        ax[1].set_ylabel("Y (voxels)")
        fig.colorbar(im, ax=ax[1], label="µm" if vox else "voxels")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with tabs[1]:
        strain = res.get("strain") or {}
        if not strain:
            st.info("Strain needs at least two blocks in every direction. Use smaller blocks or spacing.")
        else:
            labels = {"ezz": "εzz (axial, Z)", "eyy": "εyy", "exx": "εxx",
                      "eyz": "εyz", "exz": "εxz", "exy": "εxy"}
            comp = st.selectbox("Component", list(COMPONENTS_E), format_func=labels.get, key="dvc_comp")
            kk = st.slider("Block layer (Z) ", 0, max(0, nz - 1), nz // 2, key="dvc_layer_e") if nz > 1 else 0
            e = strain[comp][kk] * 100
            lim = float(np.nanpercentile(np.abs(strain[comp]) * 100, 98)) or 0.1
            fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
            im = ax[0].imshow(e, cmap="RdBu_r", vmin=-lim, vmax=lim,
                              extent=[axes[2][0], axes[2][-1], axes[1][-1], axes[1][0]])
            ax[0].set_title(f"{labels[comp]} at Z = {int(round(axes[0][kk]))}")
            ax[0].set_xlabel("X (voxels)")
            ax[0].set_ylabel("Y (voxels)")
            fig.colorbar(im, ax=ax[0], label="strain (%)")
            vals = strain[comp][np.isfinite(strain[comp])] * 100
            ax[1].hist(vals, bins=40, color="#1D5C8C")
            ax[1].set_xlabel(f"{labels[comp]} (%)")
            ax[1].set_ylabel("blocks")
            ax[1].set_title(f"mean {vals.mean():.3f}%, SD {vals.std():.3f}%")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.caption(f"Strain from central differences of the block displacements over "
                       f"{res['step']:.0f} voxels"
                       + (f" ({res['step'] * vox / 1000:.2f} mm)" if vox else "")
                       + ". Its noise falls as the spacing grows.")

    with tabs[2]:
        ok = np.all(np.isfinite(U.reshape(3, -1)), axis=0)
        meas = U.reshape(3, -1)[:, ok]
        fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
        if res.get("u_true") is not None:
            true = res["errors"]["true_at_points"].T[:, ok]
            for d, name in enumerate(("uz", "uy", "ux")):
                lo, hi = float(min(true[d].min(), meas[d].min())), float(max(true[d].max(), meas[d].max()))
                ax[d].plot([lo, hi], [lo, hi], color="#94A3B8", lw=1)
                ax[d].scatter(true[d], meas[d], s=6, color="#1D5C8C")
                ax[d].set_xlabel(f"imposed {name} (voxels)")
                ax[d].set_ylabel(f"measured {name} (voxels)")
            fig.suptitle("Measured against imposed displacement at each block centre", fontsize=10)
        else:
            for d, name in enumerate(("uz", "uy", "ux")):
                ax[d].hist(meas[d] * (vox or 1.0), bins=40, color="#1D5C8C")
                ax[d].set_xlabel(f"{name} ({'µm' if vox else 'voxels'})")
            ax[0].set_ylabel("blocks")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    c1, c2 = st.columns([1, 2])
    with c1:
        if res.get("whole_session_volume"):
            if st.button("Show displacement in the 3D viewer", key="dvc_to_viewer"):
                mag = np.sqrt(np.sum(res["dense_u"].astype(np.float32) ** 2, axis=0))
                ss["strain_volume_3d"] = (mag * (vox or 1.0)).astype(np.float32)
                ss["strain_label_3d"] = f"DVC displacement magnitude ({'µm' if vox else 'voxels'})"
                ss["strain_registered"] = True
                if vox:
                    ss["fe_voxel_mm_3d"] = vox / 1000.0
                st.success("Sent. Open the 3D viewer and choose the session strain field.")
    with c2:
        st.caption("All results (block table, strains, dense displacement volumes) can be "
                   "downloaded from **Export results** in the sidebar.")

with st.expander("Method and references"):
    st.markdown(
        "The scans are divided into overlapping cubic blocks. Each block of the reference is "
        "found in the deformed scan by upsampled phase correlation, then refined to sub-voxel "
        "precision with Gauss-Newton (Lucas-Kanade) iterations on a cubic-spline interpolation "
        "of the deformed scan. Vectors that disagree with their neighbours are found with the "
        "normalised median test and replaced. Strains are central differences of the block "
        "displacements. This is the core of local DVC as implemented in open codes such as "
        "spam, which offer much more (higher-order shape functions, global DVC, meshes); "
        "for those, export the scans and use spam directly. The code is in "
        "`trabecular/dvc.py` and `trabecular/dvc_workflow.py`; "
        "`scripts/dvc_benchmark.py` compares it with other codes on public data such as the "
        "DVC Challenge foam and wood scans.")
    for r in W.REFERENCES:
        st.markdown(f"- {r}")
