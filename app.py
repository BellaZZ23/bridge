# -*- coding: utf-8 -*-
"""app.py — entry point and page router.

The home page and the pages of the BRIDGE platform.

Run with:  streamlit run app.py

Each page still calls st.set_page_config itself, so this file must not render
anything before pg.run() (the optional password screen stops before any page
runs, so it does not clash).
"""
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

V1_PAGES = {
    "Start": [
        st.Page("home_v1.py", title="Overview", icon=":material/home:", default=True),
    ],
    "Prepare": [
        st.Page("pages/0_data_loader.py", title="Data loader", icon=":material/upload_file:"),
        st.Page("pages/0a_roi_detection.py", title="ROI detection", icon=":material/crop_free:",
                url_path="roi_detection"),
    ],
    "Run": [
        st.Page("pages/1_generator.py", title="Generator", icon=":material/grain:"),
        st.Page("pages/2_fe_solver.py", title="FE solver", icon=":material/compress:"),
        st.Page("pages/3b_dvc.py", title="DVC", icon=":material/compare_arrows:", url_path="dvc"),
        st.Page("pages/3_pipeline.py", title="Pipeline", icon=":material/account_tree:"),
    ],
    "View": [
        st.Page("pages/4_3d_viewer.py", title="3D viewer", icon=":material/view_in_ar:"),
    ],
    "Bridge": [
        st.Page("pages/5b_bridge.py", title="Dimension reduction", icon=":material/hub:",
                url_path="dimension_reduction"),
    ],
}

# ── Optional password ─────────────────────────────────────────────────────────
# Set TRABECULAR_PASSWORD (or `password` in .streamlit/secrets.toml) to ask
# visitors for a shared password before any page opens. Unset = open access.
def _required_password() -> str:
    import os
    value = os.environ.get("TRABECULAR_PASSWORD", "")
    if not value:
        try:
            value = str(st.secrets.get("password", ""))
        except Exception:
            value = ""
    return value


_password = _required_password()
if _password and not st.session_state.get("_access_granted"):
    import hmac
    st.title("BRIDGE · trabecular bone analysis")
    st.write("This preview is password protected.")
    with st.form("access"):
        attempt = st.text_input("Password", type="password")
        if st.form_submit_button("Open"):
            if hmac.compare_digest(attempt.encode(), _password.encode()):
                st.session_state["_access_granted"] = True
                st.rerun()
            else:
                st.error("That password is not right.")
    st.stop()

def _admin_enabled() -> bool:
    import os
    if os.environ.get("TRABECULAR_ADMIN_PASSWORD"):
        return True
    try:
        return bool(st.secrets.get("admin_password", ""))
    except Exception:
        return False


_pages = dict(V1_PAGES)
if _admin_enabled():
    # owner-only usage summary; the page itself asks for the password
    _pages["Owner"] = [st.Page("pages/9z_usage.py", title="Usage summary",
                               icon=":material/monitoring:", url_path="usage")]
pg = st.navigation(_pages)

# Wordmark at the top of the sidebar (and a small mark when it is collapsed).
try:
    st.logo(str(ROOT / "assets" / "logo.svg"), icon_image=str(ROOT / "assets" / "logo_mark.svg"),
            size="large")
except Exception:
    pass

# Anonymous usage log (see PRIVACY.md). Never allowed to break the app.
try:
    from usage_tracking import track_page_view
    track_page_view(pg.title)
except Exception:
    pass

st.session_state["_router_active"] = True
try:
    pg.run()
except ValueError as _e:
    # a micro-FE model above the limit of a shared server: say so plainly
    if type(_e).__name__ != "FELimitError":
        raise
    st.error(str(_e))
finally:
    # Shared sidebar block (progress, export, feedback), drawn after the page
    # so it sees this run's results; the flag is cleared so a page run on its
    # own draws the block itself.
    st.session_state.pop("_router_active", None)
    try:
        from ui_style import finish_page
        finish_page()
    except Exception:
        pass
