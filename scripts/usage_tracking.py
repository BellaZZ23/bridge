"""
scripts/usage_tracking.py
=========================
Anonymous usage log for the dashboard.

What is stored, per event: a UTC timestamp, a random per-visit id (made fresh
each time someone opens the app, not linked to a person), the edition, the
event name, the page, and a few numbers about the action (e.g. volume size).

What is never stored: names, e-mail or IP addresses, cookies, file names,
or any image data. The one exception is the feedback form: what a person
types there is stored, and an e-mail address only if they tick that they may
be contacted (switch the form off with TRABECULAR_FEEDBACK=off).

Events go to a local SQLite file (default data/usage/usage.db, which is
git-ignored). Settings, all by environment variable:

    TRABECULAR_TRACKING=off      switch the log off completely
    TRABECULAR_USAGE_DB=<path>   put the database somewhere else

Print a summary from the command line:

    python scripts/usage_tracking.py
    python scripts/usage_tracking.py --days 30

Nothing in this module is allowed to raise into the app: a broken log must
never stop someone using the tool.
"""
from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_FEEDBACK_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc   TEXT NOT NULL,
    visit    TEXT NOT NULL,
    edition  TEXT NOT NULL,
    version  TEXT,
    page     TEXT,
    rating   INTEGER,
    task     TEXT,
    message  TEXT,
    email    TEXT
)
"""
_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc   TEXT NOT NULL,
    visit    TEXT NOT NULL,
    edition  TEXT NOT NULL,
    event    TEXT NOT NULL,
    page     TEXT,
    details  TEXT
)
"""


def tracking_enabled() -> bool:
    return os.environ.get("TRABECULAR_TRACKING", "on").strip().lower() not in (
        "off", "0", "false", "no")


def db_path() -> Path:
    return Path(os.environ.get("TRABECULAR_USAGE_DB",
                               str(_ROOT / "data" / "usage" / "usage.db")))


def _connect() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path), timeout=2.0)
    con.execute(_SCHEMA)
    con.execute(_FEEDBACK_SCHEMA)
    return con


def _clean(details: dict) -> dict:
    """Keep only small, plain values so nothing personal slips in by accident."""
    out = {}
    for key, value in details.items():
        if isinstance(value, (bool, int, float)) or value is None:
            out[key] = value
        elif isinstance(value, str):
            out[key] = value[:80]
        elif isinstance(value, (list, tuple)) and len(value) <= 6:
            out[key] = [v if isinstance(v, (int, float)) else str(v)[:40] for v in value]
        else:
            out[key] = str(type(value).__name__)
    return out


def _session():
    """Streamlit session state, or None when running outside Streamlit."""
    try:
        import streamlit as st
        return st.session_state
    except Exception:
        return None


def log_event(event: str, visit: str = "-", page: str | None = None,
              edition: str | None = None, **details) -> bool:
    """Write one event. Returns True if it was stored."""
    if not tracking_enabled():
        return False
    try:
        if edition is None:
            edition = os.environ.get("TRABECULAR_EDITION", "v1").strip().lower() or "v1"
        con = _connect()
        with con:
            con.execute(
                "INSERT INTO events (ts_utc, visit, edition, event, page, details) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 str(visit), str(edition), str(event)[:60],
                 None if page is None else str(page)[:60],
                 json.dumps(_clean(details)) if details else None),
            )
        con.close()
        return True
    except Exception:
        return False


def track(event: str, **details) -> bool:
    """Log an event from inside a Streamlit page. Never raises."""
    try:
        ss = _session()
        visit, page = "-", None
        if ss is not None:
            if "_usage_visit" not in ss:
                ss["_usage_visit"] = uuid.uuid4().hex[:12]
            visit = ss["_usage_visit"]
            page = ss.get("_usage_page")
        return log_event(event, visit=visit, page=page, **details)
    except Exception:
        return False


def track_page_view(page_title: str) -> None:
    """Call once per run from the router: logs visit start and page changes."""
    try:
        ss = _session()
        if ss is None:
            return
        first = "_usage_visit" not in ss
        previous = ss.get("_usage_page")
        ss["_usage_page"] = page_title
        if first:
            track("visit_start")
        if first or previous != page_title:
            track("page_view")
    except Exception:
        pass


def feedback_enabled() -> bool:
    return os.environ.get("TRABECULAR_FEEDBACK", "on").strip().lower() not in (
        "off", "0", "false", "no")


def _app_version() -> str:
    try:
        from trabecular._version import __version__
        return str(__version__)
    except Exception:
        return "unknown"


def save_feedback(rating: int | None, task: str = "", message: str = "",
                  email: str = "", may_contact: bool = False) -> bool:
    """Store one piece of feedback. The e-mail address is kept only when the
    person ticked that they may be contacted. Returns True if stored."""
    if not feedback_enabled():
        return False
    task, message = str(task or "").strip()[:200], str(message or "").strip()[:2000]
    if rating is None and not task and not message:
        return False
    try:
        ss = _session()
        visit, page = "-", None
        if ss is not None:
            if "_usage_visit" not in ss:
                ss["_usage_visit"] = uuid.uuid4().hex[:12]
            visit, page = ss["_usage_visit"], ss.get("_usage_page")
        keep_email = str(email or "").strip()[:200] if may_contact else ""
        con = _connect()
        with con:
            con.execute(
                "INSERT INTO feedback (ts_utc, visit, edition, version, page, rating, task, message, email) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"), visit,
                 os.environ.get("TRABECULAR_EDITION", "v1").strip().lower() or "v1",
                 _app_version(), page,
                 None if rating is None else max(1, min(5, int(rating))),
                 task or None, message or None, keep_email or None))
        con.close()
        return True
    except Exception:
        return False


def feedback_rows(days: int = 30) -> list:
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    con = _connect()
    try:
        return con.execute(
            "SELECT ts_utc, page, rating, task, message, email FROM feedback "
            "WHERE ts_utc >= ? ORDER BY ts_utc DESC", (since,)).fetchall()
    finally:
        con.close()


def summary(days: int = 7) -> dict:
    """Counts for the last ``days`` days: visits, and events by name and page."""
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
    con = _connect()
    try:
        visits = con.execute(
            "SELECT COUNT(DISTINCT visit) FROM events WHERE ts_utc >= ?", (since,)
        ).fetchone()[0]
        by_event = con.execute(
            "SELECT event, COUNT(*), COUNT(DISTINCT visit) FROM events "
            "WHERE ts_utc >= ? GROUP BY event ORDER BY COUNT(*) DESC", (since,)
        ).fetchall()
        by_page = con.execute(
            "SELECT page, COUNT(*), COUNT(DISTINCT visit) FROM events "
            "WHERE ts_utc >= ? AND event = 'page_view' GROUP BY page "
            "ORDER BY COUNT(*) DESC", (since,)
        ).fetchall()
        by_day = con.execute(
            "SELECT substr(ts_utc, 1, 10), COUNT(DISTINCT visit) FROM events "
            "WHERE ts_utc >= ? GROUP BY 1 ORDER BY 1", (since,)
        ).fetchall()
        fb = con.execute(
            "SELECT COUNT(*), AVG(rating) FROM feedback WHERE ts_utc >= ?", (since,)
        ).fetchone()
    finally:
        con.close()
    return {"days": days, "visits": visits, "by_event": by_event,
            "by_page": by_page, "by_day": by_day,
            "feedback": {"count": fb[0], "mean_rating": fb[1]}}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Usage summary for the dashboard")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--feedback", action="store_true", help="also print the feedback messages")
    args = parser.parse_args()
    s = summary(args.days)
    print(f"Database: {db_path()}")
    print(f"Last {s['days']} days: {s['visits']} visits\n")
    print("Visits per day")
    for day, n in s["by_day"]:
        print(f"  {day}  {n}")
    print("\nPages opened            views  visits")
    for page, n, v in s["by_page"]:
        print(f"  {str(page):<20} {n:>6} {v:>7}")
    print("\nEvents                  count  visits")
    for event, n, v in s["by_event"]:
        print(f"  {event:<20} {n:>6} {v:>7}")
    fb = s["feedback"]
    rating = "-" if fb["mean_rating"] is None else f"{fb['mean_rating']:.1f} / 5"
    print(f"\nFeedback: {fb['count']} messages, average rating {rating}")
    if args.feedback:
        for ts, page, r, task, msg, email in feedback_rows(args.days):
            print(f"\n  {ts}  {page or '-'}  rating {r or '-'}{'  contact: ' + email if email else ''}")
            if task:
                print(f"    trying to: {task}")
            if msg:
                print(f"    {msg}")
