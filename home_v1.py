# -*- coding: utf-8 -*-
"""home_v1.py — overview page for the v1 public release (opened by app.py)."""
import sys
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="BRIDGE · trabecular bone analysis",
    page_icon=":material/biotech:",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from ui_style import inject_css, qic_pipeline_sidebar  # noqa: E402

inject_css()

try:
    sys.path.insert(0, str(ROOT))
    from trabecular._version import __version__ as _VERSION
except Exception:
    _VERSION = "unknown"

st.markdown("""
<style>
.hero { padding: 1.2rem 0 1.6rem; }
.hero-eyebrow { font-size: 0.74rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
                color: var(--accent); margin-bottom: 0.7rem; }
.hero-title { font-size: 2.4rem; font-weight: 700; color: var(--ink); line-height: 1.15; margin: 0 0 0.9rem;
              letter-spacing: -0.02em; }
.hero-sub { font-size: 1.05rem; color: var(--ink-2); line-height: 1.65; max-width: 640px; margin: 0 0 1.1rem; }
.hero-meta { font-size: 0.82rem; color: var(--muted); }
.hero-meta a { color: var(--accent); text-decoration: none; }
.qs { background: var(--surface); border: 1px solid var(--line); border-radius: 12px; padding: 1.3rem 1.4rem; }
.qs-title { font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
            color: var(--muted); margin-bottom: 0.8rem; }
.qs ol { margin: 0; padding-left: 1.1rem; color: var(--ink-2); font-size: 0.9rem; line-height: 1.9; }
.qs b { color: var(--ink); font-weight: 600; }
.step { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 1.05rem 1rem;
        min-height: 205px; display: flex; flex-direction: column; }
.step-out { margin-top: auto !important; }
.step-num { font-size: 0.72rem; font-weight: 600; color: var(--accent); letter-spacing: 0.06em; margin-bottom: 0.25rem; }
.step-name { font-size: 0.98rem; font-weight: 650; color: var(--ink); margin-bottom: 0.45rem; }
.step-body { font-size: 0.84rem; color: var(--ink-2); line-height: 1.55; }
.step-out { font-size: 0.76rem; color: var(--muted); margin-top: 0.7rem; padding-top: 0.6rem;
            border-top: 1px solid var(--line); }
.fact { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 1rem 1.05rem; height: 100%; }
.fact-val { font-size: 1.55rem; font-weight: 700; color: var(--ink); font-variant-numeric: tabular-nums; line-height: 1.1; }
.fact-lab { font-size: 0.8rem; color: var(--ink-2); margin-top: 0.35rem; line-height: 1.45; }
.fact-src { font-size: 0.72rem; color: var(--muted); margin-top: 0.4rem; }
.foot { margin-top: 2.4rem; padding-top: 1rem; border-top: 1px solid var(--line); display: flex;
        justify-content: space-between; flex-wrap: wrap; gap: 0.6rem; font-size: 0.78rem; color: var(--muted); }
</style>
""", unsafe_allow_html=True)


# ── Hero ─────────────────────────────────────────────────────────────────────
left, right = st.columns([3, 2], gap="large")
with left:
    st.markdown("""
<div class="hero">
  <div class="hero-eyebrow">Research software · University of Greenwich</div>
  <h1 class="hero-title">BRIDGE</h1>
  <p class="hero-sub">
    <b>B</b>one <b>R</b>econstruction, <b>I</b>mage <b>D</b>eformation, <b>G</b>eneration and <b>E</b>ncoding:
    trabecular bone from scan to strain to encoded data.
    Load a micro-CT scan or start from a preset, generate synthetic trabecular bone
    matched to it, simulate its mechanics with micro-finite elements, and compare
    the result with measured fields. Every step runs in the browser, and every
    result can be exported.
  </p>
  <div class="hero-meta">
    Isabella Florez, Ahmed Farhat, James Le Houx, Edoardo Altamura and Gianluca Tozzi ·
    <a href="https://github.com/BellaZZ23/bridge">Source code</a>
  </div>
</div>
""", unsafe_allow_html=True)

with right:
    st.markdown("""
<div class="qs" style="margin-top:1.4rem">
  <div class="qs-title">Quick start, no data needed</div>
  <ol>
    <li>Open <b>Generator</b> and choose a preset</li>
    <li>Press <b>Generate</b> (a few seconds)</li>
    <li>Open <b>FE solver</b> and run a compression</li>
    <li>See the strain field in the <b>3D viewer</b></li>
    <li>Download everything from <b>Export results</b> in the sidebar</li>
  </ol>
</div>
""", unsafe_allow_html=True)


# ── Workflow ─────────────────────────────────────────────────────────────────
st.markdown('<p class="section-label">Workflow</p>', unsafe_allow_html=True)

_STEPS = [
    ("01", "Load and segment", "pages/0_data_loader.py", "Data loader",
     "Upload a scan as TIFF, DICOM, NIfTI or NumPy, segment it, isolate the trabecular "
     "region and measure BV/TV, Tb.Th, Tb.Sp and Tb.N.",
     "Morphometric targets for the generator"),
    ("02", "Generate", "pages/1_generator.py", "Generator",
     "Synthesise trabecular bone from a Gaussian random field, calibrated to the target "
     "BV/TV and Tb.Th, with optional anisotropy along the loading axis.",
     "Binary volume and simulated micro-CT"),
    ("03", "Simulate", "pages/2_fe_solver.py", "FE solver",
     "Micro-FE in compression, tension or torsion with a voxel or tetrahedral solver, "
     "optionally with a modulus mapped from greyscale.",
     "Apparent modulus and full strain fields"),
    ("04", "Measure", "pages/3b_dvc.py", "DVC",
     "Measure displacement and strain between two scans by digital volume correlation, "
     "and check its accuracy on a deformation the app imposes itself.",
     "Displacement and strain maps, error"),
    ("05", "Compare", "pages/3_pipeline.py", "Pipeline",
     "Run generation and FE in one pass, align the result with a measured field and "
     "compare them on a common grid.",
     "Correlation and error between fields"),
    ("06", "View and export", "pages/4_3d_viewer.py", "3D viewer",
     "Rotate the volume and its strain field in 3D, then export volumes, fields and "
     "measurements with a manifest.",
     "NIfTI, TIFF or NumPy, plus CSV and JSON"),
    ("07", "Quantum bridge", "pages/5b_bridge.py", "Dimension reduction",
     "Generate datasets in groups, reduce each sample (morphometrics, image or strain map) "
     "to a few components and encode them for a quantum circuit.",
     "One file per sample; reduced, encoded features"),
]
cols = st.columns(4, gap="small") + st.columns(4, gap="small")
for col, (num, name, path, page, body, out) in zip(cols, _STEPS):
    with col:
        st.markdown(
            f'<div class="step"><div class="step-num">STEP {num}</div>'
            f'<div class="step-name">{name}</div><div class="step-body">{body}</div>'
            f'<div class="step-out">Output: {out}</div></div>',
            unsafe_allow_html=True,
        )
        try:
            st.page_link(path, label=f"Open {page}",
                         icon=":material/arrow_forward:")
        except Exception:
            pass        # page_link needs the router (streamlit run app.py)


# ── Evidence ─────────────────────────────────────────────────────────────────
st.markdown('<p class="section-label" style="margin-top:1.6rem">How well it works</p>',
            unsafe_allow_html=True)
_FACTS = [
    ("1st of 11", "Closest to real vertebral bone among the synthetic-bone generators "
                 "benchmarked (perforated preset).",
     "44 real micro-CT cubes, nine measures not used for matching"),
    ("≤0.5%", "Difference from BoneJ in trabecular thickness, separation and "
              "connectivity density.",
     "The same real cubes measured with both"),
    ("≤2 µm", "Agreement of the DVC with published displacements in five loaded "
              "porcine vertebrae.",
     "Published BoneDVC results"),
    ("273", "Automated tests, including FE patch tests against exact solutions.",
     "Run on every change"),
]
fcols = st.columns(4, gap="small")
for col, (val, lab, src) in zip(fcols, _FACTS):
    with col:
        st.markdown(
            f'<div class="fact"><div class="fact-val">{val}</div>'
            f'<div class="fact-lab">{lab}</div><div class="fact-src">{src}</div></div>',
            unsafe_allow_html=True,
        )


# ── Scope ────────────────────────────────────────────────────────────────────
with st.expander("What this version does and does not do"):
    st.markdown(
        "**Designed for** research and teaching on trabecular bone: making synthetic "
        "specimens with known architecture, studying how architecture drives stiffness "
        "and strain, and preparing ground truth for image-correlation methods.\n\n"
        "**Limits.** Scans above about 8 million voxels are binned on upload so the app "
        "stays responsive (the large-volume viewer shows them at full resolution when it "
        "is deployed). Micro-FE on large volumes belongs on a workstation or cluster. "
        "Results are for research use, not clinical decisions."
    )

with st.expander("What is new in BRIDGE and what it builds on"):
    st.markdown(
        "**Written for BRIDGE:** the calibrated synthetic bone generator (matched and "
        "perforated presets), the voxel and tetrahedral micro-FE workflows, the local DVC "
        "pipeline, the validation workflows and benchmark, the quantum bridge (datasets, "
        "reduction, encoded export and the reverse path) and this application.\n\n"
        "**Published methods re-implemented here:** the morphometrics follow BoneJ "
        "(Doube et al., 2010; Domander et al., 2021): Otsu thresholding, local thickness "
        "(Hildebrand and Rüegsegger, 1997; Dougherty and Kunzelmann, 2007), connectivity "
        "(Odgaard and Gundersen, 1993), mean intercept length (Harrigan and Mann, 1984) and "
        "SMI (reported, not scored; Salmon et al., 2015). The generator builds on level cuts "
        "of Gaussian random fields (Teubner, 1991). DVC uses upsampled phase correlation "
        "(Guizar-Sicairos et al., 2008) and the normalised median test (Westerweel and "
        "Scarano, 2005). PCA, UMAP, t-SNE and the encodings are standard methods.\n\n"
        "**Not part of BRIDGE:** the libraries it runs on (scikit-fem, PyAMG, scikit-image, "
        "SciPy and others), the codes it is compared with (BoneJ, spam, BoneDVC) and the "
        "datasets (Palanca et al., 2016; Dall'Ara and Palanca, 2021; Yehya et al., 2018; "
        "Soar et al., 2024). No third-party data are distributed with BRIDGE; the demo "
        "specimen is generated synthetically.\n\n"
        "Full list with references: CREDITS.md in the code repository."
    )

with st.expander("Check that this installation computes correctly (self-check)"):
    st.markdown(
        "Runs eight cases with a known answer: micro-FE on a solid block, two materials in "
        "series, torsion and a tetrahedral column; DVC on a known shift and a known strain; "
        "the thickness of a plate; and the generator's BV/TV target. Takes a few seconds.")
    if st.button("Run self-check", key="selfcheck_run"):
        from trabecular.selfcheck import run_all
        with st.spinner("Checking..."):
            st.session_state["selfcheck"] = run_all()
    res = st.session_state.get("selfcheck")
    if res:
        import pandas as pd
        n_ok = sum(r["passed"] for r in res)
        (st.success if n_ok == len(res) else st.error)(f"{n_ok} of {len(res)} checks passed.")
        st.dataframe(pd.DataFrame([{"": "pass" if r["passed"] else "FAIL", "check": r["name"],
                                    "expected": r["expected"], "got": r["got"],
                                    "what it tests": r["what"]} for r in res]),
                     hide_index=True, use_container_width=True)

st.markdown(
    f'<div class="foot"><span>University of Greenwich · Faculty of Engineering &amp; Science</span>'
    f'<span>Version {_VERSION} · MIT licence</span></div>',
    unsafe_allow_html=True,
)

qic_pipeline_sidebar()
