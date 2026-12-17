"""
scripts/ui_style.py
====================
Shared visual style for all dashboard pages.

Usage in any page::

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from ui_style import inject_css, page_header, info_card, metric_row

The CSS matches the home page (app.py) so every page feels like the same app.
"""
import os

import streamlit as st


def get_edition() -> str:
    """Which edition of the app is running: "v1" (default) or "research".

    Set the TRABECULAR_EDITION environment variable to "research" to show the
    quantum and foam pages as well.
    """
    value = os.environ.get("TRABECULAR_EDITION", "v1").strip().lower()
    return "research" if value == "research" else "v1"


def is_v1() -> bool:
    return get_edition() == "v1"


def tbth_mean_um(morph: dict) -> float:
    """Trabecular thickness to show and to pass on as a generator target.

    This is the MEAN local thickness, which is what Tb.Th conventionally
    means and what the generator's calibration matches. (Median and 90th
    percentile are still in the dict as TbTh_um_p50 / TbTh_um_p90.)
    """
    value = morph.get("TbTh_um_mean")
    return float(value if value is not None else morph["TbTh_um_p50"])


def track(event: str, **details) -> None:
    """Log an anonymous usage event (see scripts/usage_tracking.py).

    Safe to call from any page: it does nothing if tracking is switched off
    and never raises.
    """
    try:
        from usage_tracking import track as _track
        _track(event, **details)
    except Exception:
        pass


# ── Palette ─────────────────────────────────────────────────────────────────
# One restrained palette for the whole app: slate ink on a near-white page,
# a single steel-blue accent, and teal only for "done". The old per-page
# colours (C_BLUE, C_TEAL, ...) are kept as names so existing calls work, but
# they now map onto the same small set of tones.
INK      = "#0F172A"
INK_2    = "#334155"
MUTED    = "#64748B"
LINE     = "#E2E8F0"
SURFACE  = "#FFFFFF"
PAGE_BG  = "#F8FAFC"
ACCENT   = "#1D5C8C"
ACCENT_BG = "#EEF4FA"
DONE     = "#0F766E"

C_BLUE   = ACCENT
C_TEAL   = DONE
C_PURPLE = "#4C51BF"
C_CORAL  = "#B4533A"
C_BONE   = "#8C7B5E"

_CSS = """
<style>
:root {
    --ink: #0F172A; --ink-2: #334155; --muted: #64748B; --line: #E2E8F0;
    --surface: #FFFFFF; --page: #F8FAFC; --accent: #1D5C8C; --accent-bg: #EEF4FA;
    --done: #0F766E;
}
.stApp { background: var(--page); color: var(--ink); }
.block-container { max-width: 1180px; padding-top: 2rem; padding-bottom: 3.5rem; }

/* Headings */
h1, h2, h3, h4 { color: var(--ink); letter-spacing: -0.01em; }
h2 { font-weight: 650; font-size: 1.35rem; }
h3 { font-weight: 600; font-size: 1.12rem; }

/* Page header */
.page-header { margin: 0 0 1.6rem 0; padding-bottom: 1.1rem; border-bottom: 1px solid var(--line); }
.page-label {
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--accent); margin: 0 0 0.35rem 0;
}
.page-title { font-size: 1.85rem; font-weight: 700; color: var(--ink); margin: 0 0 0.35rem 0; line-height: 1.2; }
.page-sub { font-size: 0.95rem; color: var(--muted); margin: 0; max-width: 760px; line-height: 1.55; }

/* Section label */
.section-label {
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--muted); margin: 0.4rem 0 0.6rem 0;
}

/* Cards */
.ui-card, .metric-card {
    background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
    padding: 1.1rem 1.2rem; height: 100%;
}
.info-card {
    border: 1px solid var(--line); border-left: 3px solid var(--info-color, var(--accent));
    border-radius: 8px; padding: 0.9rem 1.1rem; margin-bottom: 1rem; background: var(--surface) !important;
}
.info-card p { margin: 0; font-size: 0.9rem; line-height: 1.6; color: var(--ink-2); }
.metric-val { font-size: 1.55rem; font-weight: 700; color: var(--ink); font-variant-numeric: tabular-nums; }
.metric-lab { font-size: 0.72rem; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; }

/* Streamlit widgets */
[data-testid="stMetric"] {
    background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 0.8rem 1rem;
}
[data-testid="stMetricLabel"] p { font-size: 0.78rem; color: var(--muted); font-weight: 500; }
[data-testid="stMetricValue"] { font-size: 1.55rem !important; font-weight: 600; color: var(--ink);
                               font-variant-numeric: tabular-nums; }
[data-testid="stMetricValue"] > div { white-space: normal !important; overflow: visible !important;
                                      text-overflow: clip !important; }
[data-testid="stExpander"] details { border: 1px solid var(--line); border-radius: 10px; background: var(--surface); }
[data-testid="stExpander"] summary p { font-weight: 550; color: var(--ink); }
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
    border-radius: 8px; font-weight: 550; border-color: var(--line);
}
.stTabs [data-baseweb="tab-list"] { gap: 0.25rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { font-weight: 550; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border: 1px solid var(--line); border-radius: 8px; }
hr { border-color: var(--line) !important; }

/* Sidebar */
[data-testid="stSidebar"] { background: var(--surface); border-right: 1px solid var(--line); }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
    font-size: 0.74rem !important; font-weight: 600 !important; letter-spacing: 0.08em;
    text-transform: uppercase; color: var(--muted) !important; margin-top: 0.6rem;
}
[data-testid="stSidebarNav"] a span { font-weight: 500; }

/* Badges and chips */
.badge { display: inline-block; border-radius: 999px; padding: 0.15rem 0.6rem; font-size: 0.72rem; font-weight: 600; }
.badge-green  { background: #E6F4F1; color: #0F5E57; }
.badge-blue   { background: var(--accent-bg); color: var(--accent); }
.badge-purple { background: #EEF0FB; color: #3C3F9E; }
.badge-amber  { background: #FBF3E4; color: #8A5A12; }
.badge-red    { background: #FBEDEA; color: #9B3422; }
.chip {
    display: inline-block; background: #F1F5F9; color: var(--ink-2); border-radius: 999px;
    padding: 0.15rem 0.6rem; font-size: 0.72rem; font-weight: 500; margin: 0.1rem 0.08rem;
}

/* Sidebar progress tracker */
.trk-head { display: flex; justify-content: space-between; font-size: 0.68rem; color: var(--muted);
            font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 4px; }
.trk-bar { background: #EEF2F6; border-radius: 4px; height: 4px; overflow: hidden; margin-bottom: 8px; }
.trk-fill { background: var(--accent); height: 4px; border-radius: 4px; }
.trk-row { display: flex; align-items: center; gap: 8px; padding: 2px 0; font-size: 0.8rem; }
.trk-dot { width: 7px; height: 7px; border-radius: 50%; border: 1.5px solid #CBD5E1; flex: none; }
.trk-row.done .trk-dot { background: var(--done); border-color: var(--done); }
.trk-row.done { color: var(--ink-2); }
.trk-row.todo { color: #94A3B8; }
.trk-next { margin-top: 6px; font-size: 0.74rem; color: var(--muted); }
.trk-next b { color: var(--accent); font-weight: 600; }
</style>
"""


def inject_css() -> None:
    """Call once per page after set_page_config to inject shared CSS."""
    # Markdown ends an HTML block at a blank line, which would print the rest
    # of the stylesheet as text, so blank lines are removed first.
    st.markdown("\n".join(l for l in _CSS.splitlines() if l.strip()),
                unsafe_allow_html=True)


def page_header(
    title: str,
    subtitle: str = "",
    label: str = "",
    color: str = C_BLUE,
) -> None:
    """
    Render a clean, consistent page header.

    Parameters
    ----------
    title    : Main heading text.
    subtitle : Gray caption below the title.
    label    : Small ALL-CAPS label above the title (e.g. "Stage 2 · Generator").
    color    : Kept for compatibility; the header uses the app's single accent.
    """
    label_html = (
        f'<p class="page-label">{label}</p>' if label else ""
    )
    sub_html = (
        f'<p class="page-sub">{subtitle}</p>' if subtitle else ""
    )
    st.markdown(
        f"""
<div class="page-header">
    {label_html}
    <h1 class="page-title">{title}</h1>
    {sub_html}
</div>
""",
        unsafe_allow_html=True,
    )


def section_label(text: str) -> None:
    """Small ALL-CAPS divider label before a content section."""
    st.markdown(
        f'<p class="section-label">{text}</p>',
        unsafe_allow_html=True,
    )


def info_card(
    body: str,
    color: str = C_BLUE,
    bg: str = "",
    title: str = "",
) -> None:
    """
    Render a left-bordered highlight card.

    Parameters
    ----------
    body  : HTML or plain text content.
    color : Border colour (hex).
    bg    : Background colour (hex). Defaults to a tint of `color`.
    title : Optional bold title above the body.
    """
    if not bg:
        bg = SURFACE
    title_html = (
        f'<p style="font-weight:700;font-size:0.85rem;margin:0 0 0.4rem;">{title}</p>'
        if title else ""
    )
    st.markdown(
        f"""
<div class="info-card"
     style="--info-color:{color}; --info-bg:{bg}; background:{bg};">
    {title_html}
    <p>{body}</p>
</div>
""",
        unsafe_allow_html=True,
    )


def metric_row(metrics: list[tuple[str, str, str]]) -> None:
    """
    Render a row of metric cards.

    Parameters
    ----------
    metrics : List of (value, label, color) tuples.
    """
    cols = st.columns(len(metrics), gap="medium")
    for col, (val, lab, color) in zip(cols, metrics):
        with col:
            st.markdown(
                f"""
<div class="metric-card">
    <div class="metric-val">{val}</div>
    <div class="metric-lab">{lab}</div>
</div>""",
                unsafe_allow_html=True,
            )


def badge(text: str, style: str = "blue") -> str:
    """Return an inline HTML badge string. style: green/blue/purple/amber/red."""
    return f'<span class="badge badge-{style}">{text}</span>'


def sidebar_nav_sections() -> None:
    """
    Inject visual section grouping labels into the sidebar.
    Call from app.py (or any page) once per run.
    The labels appear above the auto-generated page links using
    st.sidebar.markdown with zero-height spacers — no st.navigation
    required, so it works on any Streamlit version.
    """
    st.sidebar.markdown(
        """
<style>
/* ── Sidebar section headers ── */
.nav-section {
    font-size: 0.62rem;
    font-weight: 800;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: #aaa;
    padding: 0.55rem 0 0.1rem 0.2rem;
    border-top: 1px solid #e5e7ec;
    margin-top: 0.4rem;
}
.nav-section:first-child { border-top: none; margin-top: 0; }
</style>
""",
        unsafe_allow_html=True,
    )


def _app_version() -> str:
    try:
        from trabecular._version import __version__
        return str(__version__)
    except Exception:
        return "unknown"


def export_panel() -> None:
    """Sidebar panel that packs the session's results into one ZIP.

    Lists what is available (see trabecular/export.py), lets the user pick
    items and a volume format, builds the ZIP only when asked (it can take a
    few seconds for large volumes) and then offers it for download.
    """
    import sys
    from datetime import datetime
    from pathlib import Path
    root = str(Path(__file__).resolve().parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from trabecular.export import available_formats, available_items, build_bundle
    except Exception:
        return
    ss = st.session_state
    items = available_items(ss)
    with st.expander("Export results", expanded=False):
        if not items:
            st.caption("Nothing to export yet. Results appear here once you load a "
                       "scan, generate a volume or run the FE solver.")
            return
        st.markdown("**Include**")
        chosen = [it.key for it in items
                  if st.checkbox(it.label, value=True, key=f"export_inc_{it.key}")]
        formats = available_formats()
        fmt = st.radio("Volume format", list(formats), format_func=formats.get,
                       key="export_fmt",
                       help="NIfTI keeps the voxel size and opens in Fiji, 3D Slicer "
                            "and ITK-SNAP. TIFF opens in ImageJ/Fiji with the voxel "
                            "size set. NumPy is the exact array (Z, Y, X).")
        signature = (tuple(chosen), fmt) + tuple(
            id(it.data) for it in items if it.key in chosen)
        if st.button("Prepare download", key="export_prepare", disabled=not chosen,
                     use_container_width=True):
            with st.spinner("Packing results..."):
                data = build_bundle([it for it in items if it.key in chosen], fmt,
                                    app_version=_app_version(),
                                    settings={"edition": get_edition()})
            ss["_export_zip"] = (signature, data)
            track("export", items=len(chosen), fmt=fmt,
                  megabytes=round(len(data) / 1e6, 1))
        prepared = ss.get("_export_zip")
        if prepared and prepared[0] == signature:
            stamp = datetime.now().strftime("%Y%m%d_%H%M")
            st.download_button(
                f"Download ZIP ({len(prepared[1]) / 1e6:.1f} MB)", prepared[1],
                file_name=f"trabecular_results_{stamp}.zip", mime="application/zip",
                key="export_download", use_container_width=True, type="primary")
            st.caption("Includes README.txt and manifest.json describing every file.")


def show_notice() -> None:
    """The message of whoever runs the app (TRABECULAR_NOTICE), if one is set."""
    import os
    text = os.environ.get("TRABECULAR_NOTICE", "").strip()
    if text:
        st.sidebar.warning(text)


def qic_pipeline_sidebar() -> None:
    """
    Sidebar block shared by every page: progress through the workflow,
    export of results, feedback form and privacy note. Call once per page.

    Under the router (app.py) the block is drawn after the page has run, so
    it sits below the page's own sidebar controls and sees the results the
    page has just made. A page run on its own draws it straight away.
    """
    if st.session_state.get("_router_active"):
        st.session_state["_shared_sidebar_pending"] = True
        return
    _shared_sidebar()


def finish_page() -> None:
    """Called by app.py after a page has run: draws the shared sidebar block."""
    if st.session_state.pop("_shared_sidebar_pending", False):
        _shared_sidebar()


def _shared_sidebar() -> None:
    ss = st.session_state

    steps = [
        ("Data loaded",
         lambda s: "real_volume" in s or "d2im_scan" in s or "bone_volume" in s),
        ("Trabecular region found",
         lambda s: "real_bone_mask_trabecular" in s or "roi_method" in s),
        ("Volume generated",
         lambda s: "bone_volume" in s),
        ("FE solved",
         lambda s: "pipeline_fe" in s or "fe_results" in s),
        ("Strain field mapped",
         lambda s: s.get("strain_registered", False)),
        ("Deformation measured (DVC)",
         lambda s: "dvc_result" in s),
        ("Viewed in 3D",
         lambda s: "mesh_verts" in s),
        ("Reduced for quantum (bridge)",
         lambda s: "bridge_reduced" in s),
    ]

    title = "Progress"
    done = [fn(ss) for _, fn in steps]
    pct = int(sum(done) / len(steps) * 100)

    rows = "".join(
        f'<div class="trk-row {"done" if d else "todo"}"><span class="trk-dot"></span>{lbl}</div>'
        for (lbl, _), d in zip(steps, done))
    nxt = next((lbl for (lbl, _), d in zip(steps, done) if not d), None)
    next_html = (f'<div class="trk-next">Next: <b>{nxt}</b></div>' if nxt
                 else '<div class="trk-next">All steps complete.</div>')
    st.sidebar.markdown(
        f'<div style="height:0.6rem"></div>'
        f'<div class="trk-head"><span>{title}</span><span>{pct}%</span></div>'
        f'<div class="trk-bar"><div class="trk-fill" style="width:{pct}%"></div></div>'
        f'{rows}{next_html}',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        export_panel()

    # ── feedback form ──
    try:
        from usage_tracking import feedback_enabled, save_feedback
        if feedback_enabled():
            with st.sidebar.expander("Send feedback"):
                with st.form("feedback_form", clear_on_submit=True):
                    rating = st.select_slider(
                        "How useful is this page?", options=["-", 1, 2, 3, 4, 5], value="-",
                        help="1 = not useful, 5 = very useful")
                    task = st.text_input("What were you trying to do?", max_chars=200)
                    message = st.text_area("What worked, what didn't, what is missing?",
                                           max_chars=2000, height=110)
                    may_contact = st.checkbox("You may contact me about this")
                    email = st.text_input("E-mail (only kept if the box above is ticked)",
                                          max_chars=200)
                    if st.form_submit_button("Send"):
                        ok = save_feedback(None if rating == "-" else int(rating),
                                           task, message, email, may_contact)
                        if ok:
                            st.success("Thank you, your feedback has been saved.")
                        else:
                            st.info("Nothing to send yet: add a rating or a comment.")
    except Exception:
        pass

    show_notice()

    # ── privacy note (only shown when the usage log is switched on) ──
    try:
        from usage_tracking import tracking_enabled
        if tracking_enabled():
            st.sidebar.caption(
                "This app keeps an anonymous usage log (pages opened and "
                "buttons run). No names, IP addresses, file names or image "
                "data are stored. See PRIVACY.md."
            )
    except Exception:
        pass
