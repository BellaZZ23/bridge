"""
Page 2: FE Solver
==================
Run compression, tension, or torque on a bone volume.
Two solvers available:
  - TechMesh (scikit-fem) — tetrahedral FE, faster, heterogeneous E
  - Voxel FE (built-in)   — original voxel-based solver

Results are pushed to session state so the 3D viewer picks them up
immediately without re-running.
"""
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fe_coupling"))
from step3_generator_fe_coupling import generate_bone_volume, run_fe_analysis

try:
    from techmesh_solver import run_techmesh_analysis
    HAS_TECHMESH = True
except ImportError:
    HAS_TECHMESH = False

st.set_page_config(page_title="FE solver", page_icon=":material/biotech:", layout="wide")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from ui_style import inject_css, page_header, track, tbth_mean_um
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from trabecular.fe.common import strain_to_voxels as _strain_to_voxels, strain_to_slice as _strain_to_slice
inject_css()
from ui_style import qic_pipeline_sidebar
qic_pipeline_sidebar()
page_header(
    title="Micro-FE solver",
    subtitle="Uniaxial compression, tension, and torque — with strain field extraction and apparent modulus.",
    label="Stage 3 · Analyse",
    color="#E85D3A",
)


# ══════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════

def nodal_to_slice(mesh, values, voxel_mm, z_idx, nx, ny):
    """Nodal values on the lower face of voxel layer z_idx (upper face where
    the lower one has no node), as an (nx, ny) array."""
    out = np.full(nx * ny, np.nan)
    tol = voxel_mm * 0.1
    x, y, z = mesh.p
    values = np.asarray(values)
    # fill from the upper plane first, then let the lower plane overwrite it
    for plane in (z_idx + 1, z_idx):
        sel = np.nonzero(np.abs(z - plane * voxel_mm) < tol)[0]
        i = np.rint(x[sel] / voxel_mm).astype(int)
        j = np.rint(y[sel] / voxel_mm).astype(int)
        ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        out[i[ok] * ny + j[ok]] = values[sel[ok]]
    return out.reshape(nx, ny)


def element_to_slice(values, centroids, nx, ny, voxel_mm, mid_z_mm):
    """Element values in the voxel layer at height mid_z_mm, as (nx, ny)."""
    return _strain_to_slice(values, centroids, nx, ny, voxel_mm, mid_z_mm)


def strain_vol_from_fe(fe, bone_mask, voxel_mm, component='eps_von_mises'):
    """Element strain on the voxel grid for the 3D viewer (0 outside bone)."""
    return _strain_to_voxels(fe["strain_field"], bone_mask.shape, voxel_mm, component)


# ══════════════════════════════════════════════════════════════
# VOLUME SOURCE
# ══════════════════════════════════════════════════════════════

st.sidebar.header("Volume source")
has_generated = "bone_volume" in st.session_state
has_real      = "real_bone_mask" in st.session_state

source_options = []
if has_generated:
    source_options.append("Generated (from generator page)")
if has_real:
    source_options.append("Real µCT (from data loader)")
if not source_options:
    source_options.append("Quick generate here")

vol_source = st.sidebar.radio("Use volume from", source_options)

# ── Volume selection ──
bone_mask = None
voxel_um  = 39.0

if "Generated" in vol_source and has_generated:
    vol_data  = st.session_state["bone_volume"]
    bone_mask = vol_data["bone_mask"]
    voxel_um  = vol_data["voxel_um"]
    morph     = vol_data["morphometrics"]

elif "Real" in vol_source and has_real:
    bone_mask = st.session_state["real_bone_mask"]
    voxel_um  = st.session_state.get("real_voxel_um", 39.0)
    morph     = None

elif "Quick generate" in vol_source:
    st.subheader("Quick generate")
    qcol1, qcol2, qcol3, qcol4 = st.columns(4)
    q_bvtv = qcol1.slider("BV/TV", 0.10, 0.45, 0.30, 0.01, key="q_bvtv")
    q_xy   = qcol2.selectbox("XY", [16, 32, 48, 64], index=1, key="q_xy")
    q_z    = qcol3.selectbox("Z",  [8, 16, 24, 32],  index=1, key="q_z")
    q_seed = qcol4.number_input("Seed", value=42, key="q_seed")
    if st.button("Generate + continue", type="primary"):
        with st.spinner("Generating..."):
            vol_data = generate_bone_volume(
                nx=q_xy, ny=q_xy, nz=q_z,
                target_bvtv=q_bvtv, seed=int(q_seed), verbose=False,
            )
        st.session_state["bone_volume"] = vol_data
        st.rerun()
    st.stop()

if bone_mask is None:
    st.info("No bone volume available. Generate one in the Generator page or "
            "load a scan in the Data Loader.")
    st.stop()

voxel_mm = voxel_um / 1000.0
nz, ny, nx = bone_mask.shape

# ── Volume info ──
ic1, ic2, ic3, ic4 = st.columns(4)
ic1.metric("Volume", f"{nx}×{ny}×{nz}")
ic2.metric("BV/TV", f"{bone_mask.mean():.3f}")
if morph:
    ic3.metric("Tb.Th (mean)", f"{tbth_mean_um(morph):.0f} µm")
    ic4.metric("LCC",   f"{morph['lcc_frac']:.3f}")
else:
    ic3.metric("Voxel", f"{voxel_um:.0f} µm")
    ic4.metric("Source", "real µCT")

st.divider()


# ══════════════════════════════════════════════════════════════
# SOLVER SETTINGS SIDEBAR
# ══════════════════════════════════════════════════════════════

st.sidebar.header("Solver")

if HAS_TECHMESH:
    solver_choice = st.sidebar.radio(
        "Engine",
        ["TechMesh (scikit-fem tet)", "Voxel FE (built-in)"],
        help=(
            "TechMesh: tetrahedral mesh via Kuhn subdivision. "
            "Faster and supports heterogeneous E from grayscale.\n\n"
            "Voxel FE: original voxel-based solver."
        ),
    )
    use_techmesh = "TechMesh" in solver_choice
else:
    st.sidebar.info("TechMesh not installed. Run: pip install scikit-fem meshio")
    use_techmesh = False

st.sidebar.header("FE parameters")
load_type = st.sidebar.radio("Load case", ["compression", "tension", "torque"])

_MAT = {
    "Cortical bone":      {"E": 18000, "nu": 0.30},
    "Trabecular tissue":  {"E": 10000, "nu": 0.30},
    "Cartilage":          {"E": 10,    "nu": 0.40},
    "PLA polymer":        {"E": 3500,  "nu": 0.36},
    "Aluminium alloy":    {"E": 70000, "nu": 0.33},
    "Foam (session)":     {"E": None,  "nu": 0.30},
    "Custom":             {"E": None,  "nu": None},
}
_mat = st.sidebar.selectbox("Material preset", list(_MAT.keys()), key="fe_mat_preset")
if _mat == "Foam (session)":
    _E_def = float(st.session_state.get("fe_E_tissue_MPa",
             st.session_state.get("foam_E_MPa", 200.0)))
    _lbl   = st.session_state.get("fe_material_label", "foam from session")
    st.sidebar.caption(f"{_lbl}")
elif _MAT[_mat]["E"] is not None:
    _E_def = float(_MAT[_mat]["E"])
else:
    _E_def = float(st.session_state.get("fe_E_tissue_MPa", 18000.0))

E_bone = st.sidebar.number_input("E_tissue (MPa)", value=_E_def, step=500.0)
nu     = st.sidebar.number_input("Poisson ratio",
    value=_MAT[_mat]["nu"] if _MAT[_mat]["nu"] is not None else 0.30,
    step=0.05, min_value=0.0, max_value=0.49)

# (The "Load increments" and "Time limit" inputs that used to be here were
# never passed to the solver: it does a single linear solve with no time
# limit, so they have been removed.)

if load_type == "torque":
    strain_deg = st.sidebar.slider("Rotation (deg)", 0.1, 5.0, 0.57, 0.01)
    applied_strain = float(np.radians(strain_deg))
    st.sidebar.caption(f"= {applied_strain:.4f} rad")
else:
    applied_strain = st.sidebar.slider("Applied strain", 0.001, 0.05, 0.01, 0.001,
                                        format="%.3f")

# ── Heterogeneous E ──
use_hetero = False
if use_techmesh:
    st.sidebar.header("Material")
    use_hetero = st.sidebar.checkbox(
        "Heterogeneous E from grayscale",
        value=False,
        help=(
            "Maps grayscale intensity → per-element Young's modulus via "
            "power law: E = E_bone × (I/255)^n. "
            "Requires a grayscale volume in session."
        ),
    )
    if use_hetero:
        e_power = st.sidebar.slider("Power law exponent (n)", 1.0, 3.0, 2.0, 0.1,
            help="n=2 is standard for trabecular bone (Carter & Hayes 1977).")
        e_min   = st.sidebar.number_input("E_min (MPa)", value=100.0, step=50.0)

        gray_available = (
            "pipeline_gray" in st.session_state or
            "real_volume"   in st.session_state
        )
        if gray_available:
            st.sidebar.success("Grayscale found in session")
        else:
            st.sidebar.warning(
                "No grayscale in session. Generate one in the Generator "
                "or Pipeline page, or load a scan in the Data Loader."
            )
            use_hetero = False

# ── Subsample for large volumes ──
st.sidebar.header("Performance")
n_bone = int(bone_mask.sum())
# Full resolution is the default up to 300k bone voxels (about a minute and a
# half and 2 GB with TechMesh on a two-core machine); above that a subsample
# factor is pre-selected so the run finishes.
_auto_sub = 0 if n_bone <= 300_000 else (1 if n_bone <= 2_400_000 else 2)
if _auto_sub > 0:
    st.sidebar.warning(
        f"{n_bone:,} bone voxels — subsampling {[1, 2, 4][_auto_sub]}× has been "
        "selected so the run finishes. Choose 1 for full resolution if you "
        "have the time and memory.")
fe_sub = st.sidebar.selectbox("Subsample factor", [1, 2, 4], index=_auto_sub,
    help="2 = every second voxel, 8× fewer elements. Quick, but it changes "
         "the result: in tests on generated bone the apparent modulus moved "
         "by 9% at BV/TV 0.33 and by 24% at BV/TV 0.20, because thin "
         "trabeculae break. Use it for a first look, not for reported values.")

# ── Strain component to push to 3D viewer ──
st.sidebar.header("3D viewer output")
push_component = st.sidebar.selectbox(
    "Strain to push to 3D viewer",
    ["eps_von_mises", "eps_zz", "eps_xx", "eps_yy",
     "eps_xy", "eps_max_principal"],
)

# ── Run button ──
total_vox = nx * ny * nz
_run_vox = n_bone / fe_sub ** 3 * (1.0 if use_techmesh else 3.0)
est = ("under 15 s" if _run_vox < 40_000
       else "under a minute" if _run_vox < 120_000
       else "1–3 min" if _run_vox < 350_000
       else "several minutes and several GB of memory")
st.sidebar.caption(f"Expected run time: {est} (two-core machine).")
run_btn = st.sidebar.button(
    f"Run {load_type}",
    type="primary",
    use_container_width=True,
    help=f"{n_bone:,} bone voxels — expect {est}",
)


# ══════════════════════════════════════════════════════════════
# RUN FE
# ══════════════════════════════════════════════════════════════

if run_btn:
    _t0 = time.time()
    track("fe_run", load_type=str(load_type), shape=list(bone_mask.shape),
          subsample=int(fe_sub), techmesh=bool(use_techmesh))

    # Apply subsample
    run_mask   = bone_mask[::fe_sub, ::fe_sub, ::fe_sub]
    run_voxel  = voxel_mm * fe_sub
    run_gray   = None

    if use_hetero:
        gray_src = (st.session_state.get("pipeline_gray") or
                    st.session_state.get("real_volume"))
        if gray_src is not None:
            run_gray = gray_src[::fe_sub, ::fe_sub, ::fe_sub]

    # Results are kept for the session: running the same volume with the same
    # settings again (for example after visiting another page) is instant.
    import hashlib
    _h = hashlib.sha1(np.ascontiguousarray(run_mask, dtype=np.uint8).tobytes())
    if use_hetero and run_gray is not None:
        _h.update(np.ascontiguousarray(run_gray).tobytes())
    _key = (_h.hexdigest(), run_mask.shape, float(run_voxel), load_type, float(E_bone), float(nu),
            float(applied_strain), bool(use_techmesh), bool(use_hetero),
            float(e_min) if use_hetero else None, float(e_power) if use_hetero else None)
    _cache = st.session_state.setdefault("_fe_cache", {})
    fe = _cache.get(_key)
    if fe is not None:
        st.info("Same volume and settings as an earlier run: result reused.")
    elif use_techmesh:
        with st.spinner(
            f"TechMesh: building tet mesh + solving "
            f"({load_type}, {run_mask.shape})..."
        ):
            fe = run_techmesh_analysis(
                run_mask, run_voxel,
                load_type=load_type,
                E_bone=E_bone,
                nu=nu,
                applied_strain=applied_strain,
                grayscale=run_gray if use_hetero else None,
                E_min=e_min   if use_hetero else 100.0,
                E_power=e_power if use_hetero else 2.0,
                verbose=False,
            )
    else:
        with st.spinner(f"Voxel FE: running {load_type} ({run_mask.shape})..."):
            fe = run_fe_analysis(
                run_mask, run_voxel,
                load_type=load_type,
                E_bone=E_bone,
                nu=nu,
                applied_strain=applied_strain,
                verbose=False,
            )
    if len(_cache) >= 4 and _key not in _cache:
        _cache.pop(next(iter(_cache)))          # keep the four most recent results
    _cache[_key] = fe

    st.session_state["fe_results"]    = fe
    st.session_state["fe_bone_mask"]  = run_mask
    st.session_state["fe_voxel_mm"]   = run_voxel

    # Push strain volume to 3D viewer session
    strain_vol = strain_vol_from_fe(fe, run_mask, run_voxel, push_component)
    st.session_state["strain_volume_3d"] = strain_vol
    st.session_state["strain_label_3d"]  = push_component
    st.session_state["strain_registered"] = True
    st.session_state["fe_voxel_mm_3d"]   = run_voxel

    _wall = time.time() - _t0
    st.success(
        f"Done — {fe['n_elements']:,} elements · "
        f"wall time {_wall:.1f} s · "
        f"solve {fe['solve_time']:.1f} s · "
        f"solver: {fe.get('solver','voxel')}"
        + (f" · {fe['removed_voxels']:,} voxels not connected to both loaded faces left out"
           if fe.get("removed_voxels") else "")
    )
    st.caption("To download the strain fields, per-element results and summary, "
               "open **Export results** in the sidebar.")


# ══════════════════════════════════════════════════════════════
# RESULTS DISPLAY
# ══════════════════════════════════════════════════════════════

if "fe_results" not in st.session_state:
    st.info("Configure the solver in the sidebar and click Run.")
    st.stop()

fe        = st.session_state["fe_results"]
run_mask  = st.session_state.get("fe_bone_mask", bone_mask)
run_voxel = st.session_state.get("fe_voxel_mm",  voxel_mm)
ux, uy, uz = fe["displacement"]
strain     = fe["strain_field"]
nz_r, ny_r, nx_r = run_mask.shape
lt = fe["load_type"]

# ── Summary metrics ──
st.subheader(f"Results — {lt}  ·  solver: {fe.get('solver','voxel')}")

rc1, rc2, rc3, rc4, rc5 = st.columns(5)
rc1.metric("Elements",   f"{fe['n_elements']:,}")
rc2.metric("Nodes",      f"{fe.get('n_nodes', '—'):,}")
rc3.metric("Solve time", f"{fe['solve_time']:.1f}s")

if lt in ("compression", "tension") and fe["apparent_modulus"] is not None:
    E_app = fe["apparent_modulus"]
    voigt = fe["voigt_bound"]
    rc4.metric("E_apparent", f"{E_app:.0f} MPa")
    ratio = E_app / voigt if voigt > 0 else 0
    rc5.metric("E / Voigt", f"{ratio:.3f}",
               "PASS" if ratio <= 1.01 else "FAIL")
elif lt == "torque" and fe.get("apparent_shear_modulus") is not None:
    rc4.metric("G_apparent", f"{fe['apparent_shear_modulus']:.0f} MPa")
    rc5.metric("Applied", f"{np.degrees(applied_strain):.2f}°")

# Heterogeneous E summary
if fe.get("E_elem") is not None:
    E_e = fe["E_elem"]
    st.info(
        f"Heterogeneous E — mean: {E_e.mean():.0f} MPa  |  "
        f"min: {E_e.min():.0f}  max: {E_e.max():.0f} MPa  |  "
        f"std: {E_e.std():.0f} MPa"
    )

st.divider()

# ── 3D viewer shortcut ──
st.success(
    f"Strain field ({push_component}) pushed to 3D viewer. "
    "Switch to the **3D viewer** page to see it on the surface."
)

st.divider()

# ── Slice selector ──
mid_z = nz_r // 2
slice_idx = st.slider("Z-slice", 0, nz_r - 1, mid_z, key="fe_slice")
mid_z_mm  = (slice_idx + 0.5) * run_voxel
extent    = [0, nx_r * run_voxel, 0, ny_r * run_voxel]

has_mesh = hasattr(fe.get("mesh"), "nvertices")


# ── Row 1: Structure + displacement ──
st.subheader("Displacement fields")
d1, d2, d3, d4 = st.columns(4)

with d1:
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(run_mask[slice_idx].T, cmap='gray', origin='lower', extent=extent)
    ax.set_title(f"Bone (z={slice_idx})")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    st.pyplot(fig); plt.close()

def _disp_slice(component_vals):
    if has_mesh:
        return nodal_to_slice(fe["mesh"], component_vals,
                               run_voxel, slice_idx, nx_r, ny_r)
    else:
        # Voxel solver: reshape displacement to volume
        try:
            vol = component_vals.reshape(nz_r+1, ny_r, nx_r)
            return vol[slice_idx]
        except Exception:
            return np.full((nx_r, ny_r), np.nan)

with d2:
    mag = np.sqrt(ux**2 + uy**2 + uz**2)
    sl  = _disp_slice(mag)
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(sl.T, cmap='plasma', origin='lower', extent=extent)
    ax.set_title("|u| magnitude [mm]"); ax.set_xlabel("x [mm]")
    plt.colorbar(im, ax=ax, shrink=0.8)
    st.pyplot(fig); plt.close()

with d3:
    sl = _disp_slice(uz)
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(sl.T, cmap='RdBu', origin='lower', extent=extent)
    ax.set_title("uz [mm]"); ax.set_xlabel("x [mm]")
    plt.colorbar(im, ax=ax, shrink=0.8)
    st.pyplot(fig); plt.close()

with d4:
    sl = _disp_slice(ux)
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(sl.T, cmap='RdBu', origin='lower', extent=extent)
    ax.set_title("ux [mm]"); ax.set_xlabel("x [mm]")
    plt.colorbar(im, ax=ax, shrink=0.8)
    st.pyplot(fig); plt.close()


# ── Row 2: Strain fields ──
st.subheader("Strain fields")
s1, s2, s3 = st.columns(3)

def _strain_slice(key):
    return element_to_slice(
        strain[key], strain["centroids"],
        nx_r, ny_r, run_voxel, mid_z_mm
    )

with s1:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(_strain_slice("eps_zz").T,
                   cmap='RdBu_r', origin='lower', extent=extent)
    ax.set_title("Axial strain (ε_zz)")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    plt.colorbar(im, ax=ax, shrink=0.8)
    st.pyplot(fig); plt.close()

with s2:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(_strain_slice("eps_von_mises").T,
                   cmap='inferno', origin='lower', extent=extent)
    ax.set_title("von Mises strain")
    ax.set_xlabel("x [mm]")
    plt.colorbar(im, ax=ax, shrink=0.8)
    st.pyplot(fig); plt.close()

with s3:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(_strain_slice("eps_max_principal").T,
                   cmap='magma', origin='lower', extent=extent)
    ax.set_title("Max principal strain")
    ax.set_xlabel("x [mm]")
    plt.colorbar(im, ax=ax, shrink=0.8)
    st.pyplot(fig); plt.close()


# ── Heterogeneous E map ──
if fe.get("E_elem") is not None:
    st.subheader("Heterogeneous E map")
    E_slice = element_to_slice(
        fe["E_elem"], strain["centroids"],
        nx_r, ny_r, run_voxel, mid_z_mm
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    im0 = axes[0].imshow(E_slice.T, cmap='hot', origin='lower', extent=extent)
    axes[0].set_title(f"E per element (z={slice_idx})")
    axes[0].set_xlabel("x [mm]"); axes[0].set_ylabel("y [mm]")
    plt.colorbar(im0, ax=axes[0], label="E (MPa)")

    axes[1].hist(fe["E_elem"], bins=80, color='#378ADD',
                 alpha=0.8, edgecolor='none', density=True)
    axes[1].set_xlabel("E (MPa)"); axes[1].set_ylabel("Density")
    axes[1].set_title("E distribution across elements")
    plt.tight_layout()
    st.pyplot(fig); plt.close()


# ── Strain distribution ──
with st.expander("Strain distributions"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, label, color in [
        (axes[0], "eps_zz",          "ε_zz",        "#378ADD"),
        (axes[1], "eps_von_mises",   "von Mises",   "#E85D3A"),
        (axes[2], "eps_max_principal","Max principal","#7B2D8E"),
    ]:
        ax.hist(strain[key], bins=80, color=color, alpha=0.8,
                edgecolor='none', density=True)
        ax.set_title(label); ax.set_xlabel("Strain"); ax.set_ylabel("Density")
    plt.tight_layout()
    st.pyplot(fig); plt.close()


# ── Statistics ──
with st.expander("Strain statistics"):
    scol1, scol2 = st.columns(2)
    with scol1:
        st.json({k: {"min": round(float(strain[k].min()), 6),
                     "max": round(float(strain[k].max()), 6),
                     "mean": round(float(strain[k].mean()), 6)}
                 for k in ["eps_xx","eps_yy","eps_zz"]})
    with scol2:
        st.json({k: {"min": round(float(strain[k].min()), 6),
                     "max": round(float(strain[k].max()), 6),
                     "mean": round(float(strain[k].mean()), 6)}
                 for k in ["eps_xy","eps_von_mises","eps_max_principal"]})