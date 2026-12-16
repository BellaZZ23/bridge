"""
Page 1: Bone Volume Generator
==============================
Interactive controls for the v15.3 zero-crossing generator.
All parameters exposed with published honeycomb defaults.

Fixes vs previous version:
  - aniso_ratio now passed to generate_bone_volume() (stretches the field
    along Z; 2.0 matched real vertebral bone in the generator benchmark)
  - optional architecture check (DA, Conn.D, SMI, correlation lengths) and
    the benchmark results against other generators, from
    assets/generator_benchmark.json
  - pipeline_gray, pipeline_mask, pipeline_voxel_mm pushed to session
    after generation so FE solver (heterogeneous E) and pipeline page
    can use them without re-generating
  - real scan texture shown alongside synthetic for visual calibration
"""
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fe_coupling"))
from step3_generator_fe_coupling import (
    generate_bone_volume,
    generate_bone_volume_calibrated,
    generate_grayscale,
)

st.set_page_config(page_title="Bone generator", page_icon=":material/biotech:", layout="wide")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from ui_style import inject_css, page_header, info_card, track, tbth_mean_um
inject_css()
from ui_style import qic_pipeline_sidebar
qic_pipeline_sidebar()

_ROOT = Path(__file__).resolve().parent.parent
_BENCHMARK = _ROOT / "assets" / "generator_benchmark.json"


@st.cache_data(show_spinner=False)
def load_benchmark():
    """Results of scripts/compare_generators.py (report --publish), or None."""
    import json
    try:
        return json.loads(_BENCHMARK.read_text())
    except (OSError, ValueError):
        return None


def architecture_measures(mask, voxel_um):
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    from trabecular.generator_comparison import measure
    m = measure(np.asarray(mask).astype(bool), float(voxel_um), fe=False)
    return {k: m[k] for k in ("DA", "ConnD_per_mm3", "SMI", "corr_len_xy_um",
                              "corr_len_z_um", "corr_ratio", "BSBV_per_mm")}


def show_architecture(arch):
    bench = load_benchmark()
    ref = (bench or {}).get("metrics", {}).get("ours", {})
    def real(k, fmt):
        return f"real {format(ref[k]['real_mean'], fmt)}" if k in ref else None
    st.markdown("**Architecture** (benchmark measures; Z is the anisotropy axis)")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("DA", f"{arch['DA']:.2f}", real("DA", ".2f"), delta_color="off",
              help="Degree of anisotropy from mean intercept length: 0 = isotropic.")
    a2.metric("Conn.D", f"{arch['ConnD_per_mm3']:.1f} /mm³", real("ConnD_per_mm3", ".1f"),
              delta_color="off", help="Connectivity density, (1 - Euler number) / volume.")
    a3.metric("SMI", f"{arch['SMI']:.2f}", real("SMI", ".2f"), delta_color="off",
              help="Structure model index: 0 plates, 3 rods; negative = concave plates.")
    a4.metric("Corr. length Z / XY", f"{arch['corr_ratio']:.2f}", real("corr_ratio", ".2f"),
              delta_color="off", help="How much further the structure stays correlated along Z.")
    if ref:
        st.caption("Grey figures: mean of the 44 real vertebral micro-CT cubes in the benchmark.")


_BENCH_LABELS = {
    "real_other": "Real bone, other specimen (floor)",
    "ours_aniso": "This generator, anisotropy 2.0, close 1",
    "ours_c1": "This generator, isotropic, close 1",
    "ours": "This generator, isotropic, close 3",
    "voronoi_rods": "Voronoi rods (open cell)",
    "voronoi_plates": "Voronoi plates (closed cell)",
    "gyroid": "Gyroid (TPMS)",
    "blobs": "Blobs (level-cut Gaussian field)",
    "spinodoid": "Spinodoid",
}


def show_benchmark():
    bench = load_benchmark()
    with st.expander("How this generator compares with other methods"):
        if not bench:
            st.caption("No benchmark results found. Run scripts/compare_generators.py "
                       "and then `report --publish` (see the README).")
            return
        o = bench["overall"]
        order = sorted(o, key=lambda m: o[m]["mean_abs_smd"])
        st.markdown(
            f"Each method was matched to {bench['n_real']} cubes of real vertebral "
            f"trabecular bone ({bench['cube']}³ voxels at {bench['voxel_um']:.0f} µm, "
            f"{bench['n_specimens']} specimens) on BV/TV and Tb.Th, then scored on nine "
            "measures it was not tuned to: spacing, number, surface, connectivity, "
            "anisotropy, two-point correlation and micro-FE stiffness along two "
            "axes. The score is the mean difference from real bone in real standard "
            "deviations; lower is better.")
        labels = [_BENCH_LABELS.get(m, m) for m in order]
        fig, ax = plt.subplots(figsize=(8, 0.42 * len(order) + 0.8))
        y = np.arange(len(order))[::-1]
        colours = ["#1D9E75" if m.startswith("ours") else
                   ("#9ca3af" if m == "real_other" else "#94a3b8") for m in order]
        ax.barh(y, [o[m]["mean_abs_smd"] for m in order], color=colours, height=0.65)
        for yi, m in zip(y, order):
            ax.text(o[m]["mean_abs_smd"] + 0.05, yi, f"{o[m]['mean_abs_smd']:.2f}",
                    va="center", fontsize=8)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("mean |difference from real bone| (real SDs)", fontsize=8)
        ax.tick_params(axis="x", labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        rows = [{"Method": _BENCH_LABELS.get(m, m),
                 "All measures": round(o[m]["mean_abs_smd"], 2),
                 "Direction-free": round(o[m]["iso_mean_abs_smd"], 2),
                 "Anisotropy": round(o[m]["aniso_mean_abs_smd"], 2),
                 "Classifier accuracy": round(o[m]["c2st_accuracy"], 2)} for m in order]
        st.dataframe(rows, hide_index=True, use_container_width=True)
        st.caption("Classifier accuracy: how well a logistic regression tells the "
                   "method's cubes from real ones (0.5 = indistinguishable).")
page_header(
    title="Bone volume generator",
    subtitle="v15.3 zero-crossing Gaussian random field — morphometrically calibrated trabecular bone.",
    label="Stage 2 · Generate",
    color="#1D9E75",
)

# ── Targets from Data Loader ──────────────────────────────────
real_targets = st.session_state.get("target_from_real")
if real_targets:
    info_card(
        body=f"BV/TV = <b>{real_targets['bvtv']:.3f}</b> &nbsp;·&nbsp; "
             f"Tb.Th = <b>{real_targets['tbth_um']:.0f} µm</b> &nbsp;·&nbsp; "
             f"Volume = <b>{real_targets['nx']}×{real_targets['ny']}×{real_targets['nz']}</b>",
        title="Morphometric targets from Data Loader",
        color="#1D9E75",
    )
    default_bvtv  = real_targets["bvtv"]
    default_tbth  = int(real_targets["tbth_um"])
    default_voxel = real_targets["voxel_um"]
else:
    default_bvtv, default_tbth, default_voxel = 0.33, 180, 39.0



# ══════════════════════════════════════════════════════════════
# BONE PRESETS (main panel)
# ══════════════════════════════════════════════════════════════
st.markdown('<p style="font-size:0.68rem;font-weight:700;letter-spacing:0.14em;'
            'text-transform:uppercase;color:#aaa;margin-bottom:0.4rem;">'
            'Bone presets — click to load targets into the sidebar sliders</p>',
            unsafe_allow_html=True)

_p1, _p2, _p3, _p4 = st.columns(4)
if _p1.button("Osteoporotic", use_container_width=True,
              help="BV/TV 0.12 · Tb.Th 80 µm · low density"):
    st.session_state["gen_bvtv"] = 0.12
    st.session_state["gen_tbth"] = 80
    st.rerun()
if _p2.button("Borderline", use_container_width=True,
              help="BV/TV 0.20 · Tb.Th 120 µm · mild loss"):
    st.session_state["gen_bvtv"] = 0.20
    st.session_state["gen_tbth"] = 120
    st.rerun()
if _p3.button("Healthy adult", use_container_width=True,
              help="BV/TV 0.33 · Tb.Th 180 µm · normal range"):
    st.session_state["gen_bvtv"] = 0.33
    st.session_state["gen_tbth"] = 180
    st.rerun()
if _p4.button("Dense bone", use_container_width=True,
              help="BV/TV 0.42 · Tb.Th 220 µm · high density"):
    st.session_state["gen_bvtv"] = 0.42
    st.session_state["gen_tbth"] = 220
    st.rerun()
if st.button("Matched preset (vertebral; anisotropic, no perforation)", use_container_width=True,
             help="BV/TV 0.41 · Tb.Th 210 µm · anisotropy 2.0 · close 1 · warp 1.2/12 — the settings "
                  "that came closest to the real vertebral cubes in the benchmark "
                  "(see 'How this generator compares' below)"):
    st.session_state["gen_bvtv"] = 0.41
    st.session_state["gen_tbth"] = 210
    st.session_state["gen_aniso"] = 2.0
    st.session_state["gen_close"] = 1
    st.session_state["gen_calibrate"] = True
    # the generator settings used in the benchmark (scripts/compare_generators.py)
    st.session_state["gen_warp_amp"] = 1.2
    st.session_state["gen_warp_sigma"] = 12.0
    st.session_state["gen_min_component"] = 400
    st.session_state["gen_perf"] = 0.0
    st.session_state["gen_smooth"] = 0.35
    st.rerun()
if st.button("Perforated preset (vertebral; closest overall)", use_container_width=True,
             help="As above plus perforation 0.15 and surface smoothing 0.8. Closest to the real "
                  "vertebral cubes overall (connectivity and orientation much closer), but about "
                  "14% less stiff axially; use the preset above when stiffness matters most."):
    st.session_state.update({"gen_bvtv": 0.41, "gen_tbth": 210, "gen_aniso": 2.0, "gen_close": 1,
                             "gen_calibrate": True, "gen_warp_amp": 1.2, "gen_warp_sigma": 12.0,
                             "gen_min_component": 400, "gen_perf": 0.15, "gen_smooth": 0.8})
    st.rerun()

st.markdown("""
<div style="background:#f3f9ff;border-radius:10px;padding:0.7rem 1rem;
            margin-bottom:0.8rem;font-size:0.82rem;color:#444;line-height:1.5;">
  <b>Morphometric targets</b> drive the generator's calibration loop.
  Set BV/TV and Tb.Th in the sidebar sliders, or pick a preset above.
  <span style="color:#888;">BV/TV = bone volume fraction · Tb.Th = trabecular thickness</span>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════

# ── Morphometric targets ──
st.sidebar.header("Morphometric targets")
target_bvtv    = st.sidebar.slider("Target BV/TV", 0.05, 0.50, st.session_state.get("gen_bvtv", default_bvtv), 0.01, key="gen_bvtv")
tbth_um        = st.sidebar.slider("Target Tb.Th (µm)", 80, 300, st.session_state.get("gen_tbth", default_tbth), 5, key="gen_tbth")
calibrate_tbth = st.sidebar.checkbox(
    "Calibrate Tb.Th (iterative)", value=st.session_state.get("gen_calibrate", bool(real_targets)),
    help="Iteratively adjusts base_sigma to match target Tb.Th. Slower but more accurate.",
    key="gen_calibrate",
)

# ── Volume geometry ──
st.sidebar.header("Volume geometry")
gcol1, gcol2 = st.sidebar.columns(2)
with gcol1:
    nx = st.selectbox("XY size (voxels)", [32, 48, 64, 96, 128], index=4)
with gcol2:
    nz = st.selectbox("Z slices", [16, 24, 32, 40, 60], index=3)
voxel_um = st.sidebar.number_input("Voxel size (µm)", value=default_voxel, step=1.0)

# ── Field parameters ──
st.sidebar.header("Field parameters")
base_sigma  = st.sidebar.slider(
    "Base sigma", 1.0, 6.0, 2.2, 0.1,
    help="Spatial frequency of the Gaussian field. Higher = coarser plates.",
)
aniso_ratio = st.sidebar.slider(
    "Anisotropy ratio (Z)", 0.5, 3.0, st.session_state.get("gen_aniso", 1.0), 0.1,
    help="1.0 = isotropic. Above 1 the structure is stretched along Z, as in "
         "vertebral bone loaded along the spine. Against real vertebral "
         "micro-CT, 2.0 matched its degree of anisotropy and its axial to "
         "transverse stiffness ratio (about 2).",
    key="gen_aniso",
)
perforation = st.sidebar.slider(
    "Perforation", 0.0, 0.4, st.session_state.get("gen_perf", 0.0), 0.05,
    help="Fraction of the volume kept free of bone by a second, coarser random "
         "field: punches holes in the walls, so plates become perforated plates "
         "and rods. 0 = the original generator.",
    key="gen_perf",
)
smoothing = st.sidebar.slider(
    "Surface smoothing", 0.35, 1.5, st.session_state.get("gen_smooth", 0.35), 0.05,
    help="Gaussian rounding of the walls (voxels). Larger values give smoother "
         "surfaces and a lower BS/BV; 0.35 = the original generator.",
    key="gen_smooth",
)

# ── Elastic warp ──
st.sidebar.header("Elastic warp")
warp_amp   = st.sidebar.slider(
    "Warp amplitude", 0.0, 3.0, st.session_state.get("gen_warp_amp", 2.0), 0.1,
    help="Deformation strength. Higher = more natural irregularity.",
    key="gen_warp_amp",
)
warp_sigma = st.sidebar.slider(
    "Warp sigma", 3.0, 25.0, st.session_state.get("gen_warp_sigma", 10.0), 0.5,
    help="Correlation length of the deformation field.",
    key="gen_warp_sigma",
)

# ── Morphological cleanup ──
st.sidebar.header("Morphological cleanup")
proto_close_iters = st.sidebar.slider(
    "Close iterations", 0, 6, st.session_state.get("gen_close", 1), 1,
    help="Binary closing to connect gaps. More = thicker, more connected. "
         "Above 1 it sets a floor on Tb.Th (about 215-250 µm at BV/TV 0.35-0.45 "
         "with 3 iterations), so thin targets cannot be reached.",
    key="gen_close",
)
min_component = st.sidebar.slider(
    "Min component size", 0, 1000, st.session_state.get("gen_min_component", 200), 50,
    help="Remove disconnected fragments smaller than this (voxels).",
    key="gen_min_component",
)

# ── Grayscale synthesis ──
st.sidebar.header("Grayscale synthesis")
show_grayscale   = st.sidebar.checkbox("Generate grayscale", value=True)
bone_mean        = st.sidebar.slider("Bone mean intensity", 50, 200, 90, 5)
marrow_mean      = st.sidebar.slider("Marrow mean intensity", 5, 50, 15, 1)
solid_fill_sigma = st.sidebar.slider(
    "Solid fill sigma", 0.2, 2.0, 0.8, 0.1,
    help="Distance-based fill smoothness inside bone.",
)
noise_sd   = st.sidebar.slider("Noise SD", 0.0, 10.0, 2.0, 0.5)
bg_tex_sd  = st.sidebar.slider("Background texture SD", 0.0, 5.0, 0.5, 0.1)

# ── Reproducibility ──
st.sidebar.header("Reproducibility")
seed = st.sidebar.number_input("Random seed", value=100, step=1)
measure_arch = st.sidebar.checkbox(
    "Measure architecture after generating", value=False,
    help="Degree of anisotropy, connectivity density, SMI and correlation "
         "lengths, the measures used in the generator benchmark. Adds a few "
         "seconds.",
)

# ── Size estimate ──
total_voxels = nx * nx * nz
est_time = (
    "~30–60s generation, ~2–5min FE" if total_voxels > 200_000
    else "~5–15s generation, ~30–90s FE" if total_voxels > 50_000
    else "~1–3s generation, ~10–30s FE"
)


# ══════════════════════════════════════════════════════════════
# GENERATE
# ══════════════════════════════════════════════════════════════

if st.sidebar.button(
    f"Generate {nx}×{nx}×{nz} volume",
    type="primary",
    use_container_width=True,
    help=f"{total_voxels:,} voxels — {est_time}",
):
    track("generate", nx=int(nx), nz=int(nz), target_bvtv=float(target_bvtv),
          calibrated=bool(calibrate_tbth))
    spinner_msg = f"Generating {nx}×{nx}×{nz} (BV/TV={target_bvtv:.2f}"
    spinner_msg += f", Tb.Th→{tbth_um} µm..." if calibrate_tbth else ")..."

    with st.spinner(spinner_msg):
        shared_kwargs = dict(
            nx=nx, ny=nx, nz=nz,
            voxel_um=voxel_um,
            base_sigma=base_sigma,
            warp_amp=warp_amp,
            warp_sigma=warp_sigma,
            close_iters=proto_close_iters,
            min_component=min_component,
            seed=int(seed),
            verbose=False,
            aniso_ratio=float(aniso_ratio),
            perforation=float(perforation),
            smoothing=float(smoothing),
        )

        if calibrate_tbth:
            vol = generate_bone_volume_calibrated(
                target_bvtv=target_bvtv,
                target_tbth_um=float(tbth_um),
                **shared_kwargs,
            )
        else:
            vol = generate_bone_volume(
                target_bvtv=target_bvtv,
                **shared_kwargs,
            )

    bone_mask = vol["bone_mask"]
    morph     = vol["morphometrics"]
    nz_a, ny_a, nx_a = bone_mask.shape

    if calibrate_tbth and not vol.get("tbth_converged", True):
        st.warning(
            f"Tb.Th calibration did not reach the target: asked for {tbth_um} µm, "
            f"got {vol['tbth_achieved_um']:.0f} µm. The reachable range depends on "
            "BV/TV and close iterations; try fewer close iterations or a "
            "different BV/TV."
        )
    voxel_mm  = voxel_um / 1000.0

    # Generate grayscale
    gray = None
    if show_grayscale:
        with st.spinner("Generating grayscale..."):
            gray = generate_grayscale(
                bone_mask, seed=int(seed),
                bone_mean=bone_mean, marrow_mean=marrow_mean,
                solid_fill_sigma=solid_fill_sigma,
                noise_sd=noise_sd, bg_tex_sd=bg_tex_sd,
            )

    # ── Push to session ──────────────────────────────────────
    st.session_state["bone_volume"]       = vol
    st.session_state["pipeline_mask"]     = bone_mask          # ← new
    st.session_state["pipeline_voxel_mm"] = voxel_mm           # ← new
    st.session_state["gray_params"] = {
        "bone_mean": bone_mean, "marrow_mean": marrow_mean,
        "solid_fill_sigma": solid_fill_sigma,
        "noise_sd": noise_sd, "bg_tex_sd": bg_tex_sd,
    }
    if gray is not None:
        st.session_state["pipeline_gray"] = gray                # ← new


    # ══════════════════════════════════════════════════════════
    # RESULTS
    # ══════════════════════════════════════════════════════════

    # Morphometrics row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("BV/TV",     f"{morph['BVTV']:.3f}",
              f"{morph['BVTV']-target_bvtv:+.3f} vs target")
    c2.metric("Tb.Th mean", f"{morph['TbTh_um_mean']:.0f} µm")
    c3.metric("Tb.N",      f"{morph['TbN_per_mm']:.2f} /mm")
    c4.metric("Tb.Sp p50", f"{morph['TbSp_um_p50']:.0f} µm")
    c5.metric("LCC",       f"{morph['lcc_frac']:.3f}",
              "connected" if morph['lcc_frac'] >= 0.99 else "fragmented")

    st.session_state.pop("gen_architecture", None)
    if measure_arch:
        with st.spinner("Measuring architecture..."):
            arch = architecture_measures(bone_mask, voxel_um)
        st.session_state["gen_architecture"] = arch
        show_architecture(arch)

    st.divider()

    # Slice viewer
    mid_z     = nz_a // 2
    slice_idx = st.slider("Z-slice", 0, nz_a - 1, mid_z)
    extent    = [0, nx_a*voxel_mm, 0, ny_a*voxel_mm]

    # Determine columns: 3 synthetic + optional real reference
    has_real_scan = "real_volume" in st.session_state
    n_cols        = 4 if has_real_scan else 3
    cols          = st.columns(n_cols)

    # Col 0: binary mask
    with cols[0]:
        st.subheader("Binary mask")
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.imshow(bone_mask[slice_idx].T, cmap='gray',
                  origin='lower', extent=extent)
        ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
        ax.set_title(f"z-slice {slice_idx}")
        st.pyplot(fig); plt.close()

    # Col 1: synthetic grayscale
    with cols[1]:
        if gray is not None:
            st.subheader("Synthetic µCT")
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.imshow(gray[slice_idx].T, cmap='gray', origin='lower',
                      extent=extent, vmin=0, vmax=255)
            ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
            ax.set_title(f"Grayscale z-slice {slice_idx}")
            st.pyplot(fig); plt.close()
        else:
            st.info("Enable grayscale synthesis in sidebar.")

    # Col 2: max intensity projection
    with cols[2]:
        st.subheader("Max intensity projection")
        fig, ax = plt.subplots(figsize=(5, 5))
        mip_src = gray if gray is not None else bone_mask
        mip     = mip_src.max(axis=0)
        cmap_mip = 'gray'
        vmin_mip = (0, 255) if gray is not None else (None, None)
        kwargs   = dict(cmap=cmap_mip, origin='lower', extent=extent)
        if gray is not None:
            kwargs.update(vmin=0, vmax=255)
        ax.imshow(mip.T, **kwargs)
        ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
        ax.set_title("MIP (z-axis)")
        st.pyplot(fig); plt.close()

    # Col 3 (optional): real scan reference for visual comparison
    if has_real_scan:
        real_vol    = st.session_state["real_volume"]
        real_vox_um = st.session_state.get("real_voxel_um", voxel_um)
        real_vox_mm = real_vox_um / 1000.0
        nz_r, ny_r, nx_r = real_vol.shape
        real_z   = min(slice_idx, nz_r - 1)
        ext_real = [0, nx_r*real_vox_mm, 0, ny_r*real_vox_mm]

        with cols[3]:
            st.subheader("Real µCT (reference)")
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.imshow(real_vol[real_z].T, cmap='gray', origin='lower',
                      extent=ext_real, vmin=0, vmax=255)
            ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
            ax.set_title(f"Real z-slice {real_z}")
            st.pyplot(fig); plt.close()

        # Intensity distribution comparison
        if gray is not None:
            with st.expander("Intensity comparison: synthetic vs real"):
                fig, ax = plt.subplots(figsize=(10, 3))
                ax.hist(gray.ravel(), bins=128, alpha=0.5, density=True,
                        color='#378ADD', label='Synthetic', edgecolor='none')
                ax.hist(real_vol.ravel(), bins=128, alpha=0.5, density=True,
                        color='#E85D3A', label='Real', edgecolor='none')
                ax.axvline(marrow_mean, color='#993C1D', ls='--',
                           label=f'Marrow target={marrow_mean}')
                ax.axvline(bone_mean, color='#0F6E56', ls='--',
                           label=f'Bone target={bone_mean}')
                ax.set_xlabel("Intensity"); ax.set_ylabel("Density")
                ax.legend(); ax.set_xlim(0, 255)
                st.pyplot(fig); plt.close()

    # Intensity histogram (synthetic only)
    if gray is not None and not has_real_scan:
        with st.expander("Intensity histogram"):
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.hist(gray.ravel(), bins=128, color='#378ADD', alpha=0.8,
                    edgecolor='none', density=True)
            ax.axvline(marrow_mean, color='#993C1D', ls='--',
                       label=f'Marrow mean={marrow_mean}')
            ax.axvline(bone_mean, color='#0F6E56', ls='--',
                       label=f'Bone mean={bone_mean}')
            ax.set_xlabel("Intensity"); ax.set_ylabel("Density")
            ax.legend(); ax.set_xlim(0, 255)
            st.pyplot(fig); plt.close()

    # Full morphometrics
    with st.expander("Full morphometric measurements"):
        mcol1, mcol2 = st.columns(2)
        with mcol1:
            st.json({
                "BV/TV":          round(morph["BVTV"], 4),
                "Tb.Th mean (µm)": round(morph["TbTh_um_mean"], 1),
                "Tb.Th p50 (µm)": round(morph["TbTh_um_p50"], 1),
                "Tb.Th p90 (µm)": round(morph["TbTh_um_p90"], 1),
                "Tb.N (/mm)":     round(morph["TbN_per_mm"], 3),
            })
        with mcol2:
            st.json({
                "Tb.Sp p50 (µm)": round(morph["TbSp_um_p50"], 1),
                "Tb.Sp p90 (µm)": round(morph["TbSp_um_p90"], 1),
                "Euler number":   morph["Euler"],
                "LCC fraction":   round(morph["lcc_frac"], 4),
                "Components":     morph["n_components"],
            })

    # Calibration log
    with st.expander("Calibration details"):
        st.json(vol["calibration"])
        if "calibration_log" in vol:
            st.markdown("**Tb.Th calibration iterations:**")
            for step in vol["calibration_log"]:
                st.text(f"  σ={step['sigma']:.3f} → Tb.Th={step['tbth_um']:.1f} µm")

    # Parameters used (useful for reproducibility)
    with st.expander("Parameters used"):
        st.json({
            "nx": nx_a, "ny": ny_a, "nz": nz_a,
            "voxel_um": voxel_um,
            "target_bvtv": target_bvtv,
            "target_tbth_um": tbth_um if calibrate_tbth else None,
            "base_sigma": base_sigma,
            "aniso_ratio": aniso_ratio,
            "warp_amp": warp_amp,
            "warp_sigma": warp_sigma,
            "close_iters": proto_close_iters,
            "min_component": min_component,
            "seed": int(seed),
            "calibrated": calibrate_tbth,
        })

    st.success(
        f"Volume: {nx_a}×{ny_a}×{nz_a} | seed={vol['seed']} | "
        f"BV/TV={morph['BVTV']:.3f} (target {target_bvtv:.3f}) | "
        f"aniso={aniso_ratio:.1f} | "
        f"{'greyscale ready' if gray is not None else 'no greyscale'}"
    )
    st.caption("To download the volume, greyscale and measurements, open "
               "**Export results** in the sidebar. To generate many volumes at once, in "
               "one or more groups with one file per sample, use **Dimension reduction → "
               "Datasets**.")

else:
    if "bone_volume" in st.session_state:
        vol   = st.session_state["bone_volume"]
        morph = vol["morphometrics"]
        st.info(
            f"Previous volume in session: "
            f"{vol['bone_mask'].shape[2]}×{vol['bone_mask'].shape[1]}×{vol['bone_mask'].shape[0]} | "
            f"BV/TV={morph['BVTV']:.3f} | "
            f"Tb.Th={tbth_mean_um(morph):.0f} µm | "
            f"{'greyscale ready' if 'pipeline_gray' in st.session_state else 'no greyscale'}"
        )
        st.caption("Click **Generate** for a new volume, or go to FE solver / Pipeline.")
        if "gen_architecture" in st.session_state:
            show_architecture(st.session_state["gen_architecture"])
    else:
        st.info(
            "Set parameters in the sidebar and click **Generate**. "
            "Defaults: 128×128×40, BV/TV=0.33, sigma=2.2, warp=2.0, close=1."
        )

show_benchmark()
