"""
Page: Usage summary (owner only)
================================
Visits, pages, actions and feedback from the anonymous usage log
(scripts/usage_tracking.py, see PRIVACY.md). The router only lists this page
when TRABECULAR_ADMIN_PASSWORD (or ``admin_password`` in
.streamlit/secrets.toml) is set, and the page asks for that password.
"""
import hmac
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

st.set_page_config(page_title="Usage summary", page_icon=":material/biotech:", layout="wide")
from ui_style import inject_css, metric_row, page_header  # noqa: E402

inject_css()
page_header(title="Usage summary", subtitle="Anonymous usage log and feedback. Visible to the owner only.",
            label="Owner")


def admin_password() -> str:
    value = os.environ.get("TRABECULAR_ADMIN_PASSWORD", "")
    if not value:
        try:
            value = str(st.secrets.get("admin_password", ""))
        except Exception:
            value = ""
    return value


pw = admin_password()
if not pw:
    st.info("Set TRABECULAR_ADMIN_PASSWORD to use this page.")
    st.stop()
if not st.session_state.get("_admin_ok"):
    with st.form("admin_login"):
        attempt = st.text_input("Owner password", type="password")
        if st.form_submit_button("Open"):
            if hmac.compare_digest(attempt.encode(), pw.encode()):
                st.session_state["_admin_ok"] = True
                st.rerun()
            else:
                st.error("That password is not right.")
    st.stop()

import pandas as pd  # noqa: E402
import usage_tracking as ut  # noqa: E402

days = st.select_slider("Period (days)", [1, 7, 30, 90, 365], 30, key="usage_days")
try:
    s = ut.summary(days)
except Exception as exc:                          # noqa: BLE001
    st.error(f"Could not read the usage log at {ut.db_path()}: {exc}")
    st.stop()
fb = s["feedback"]
runs = sum(n for e, n, _ in s["by_event"] if e != "page_view")
metric_row([(str(s["visits"]), "Visits", ""),
            (str(sum(n for _, n, _ in s["by_page"])), "Pages opened", ""),
            (str(runs), "Actions run", ""),
            (f"{fb['count']} · {fb['mean_rating']:.1f}/5" if fb["mean_rating"] else str(fb["count"]),
             "Feedback · mean rating", "")])
if s["by_day"]:
    st.markdown("**Visits per day**")
    st.bar_chart(pd.DataFrame(s["by_day"], columns=["day", "visits"]).set_index("day"))
c1, c2 = st.columns(2)
with c1:
    st.markdown("**Pages**")
    st.dataframe(pd.DataFrame(s["by_page"], columns=["page", "views", "visits"]),
                 hide_index=True, use_container_width=True)
with c2:
    st.markdown("**Actions**")
    st.dataframe(pd.DataFrame(s["by_event"], columns=["event", "count", "visits"]),
                 hide_index=True, use_container_width=True)
rows = ut.feedback_rows(days)
st.markdown(f"**Feedback ({len(rows)})**")
if rows:
    df = pd.DataFrame(rows, columns=["time (UTC)", "page", "rating", "task", "message", "e-mail"])
    st.dataframe(df, hide_index=True, use_container_width=True)
    st.download_button("Download feedback (CSV)", df.to_csv(index=False).encode(),
                       file_name="feedback.csv", mime="text/csv")
st.caption(f"Log: {ut.db_path()}. Nothing here identifies a visitor; e-mails appear only "
           "when the visitor ticked the consent box.")
