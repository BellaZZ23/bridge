"""Tests for scripts/usage_tracking.py: the anonymous usage log."""
import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import usage_tracking as ut


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / "usage" / "usage.db"
    monkeypatch.setenv("TRABECULAR_USAGE_DB", str(path))
    monkeypatch.delenv("TRABECULAR_TRACKING", raising=False)
    return path


def _rows(path):
    con = sqlite3.connect(str(path))
    rows = con.execute("SELECT visit, edition, event, page, details FROM events").fetchall()
    con.close()
    return rows


def test_event_is_written(db):
    assert ut.log_event("generate", visit="abc", page="Generator", nx=64, calibrated=True)
    rows = _rows(db)
    assert len(rows) == 1
    visit, edition, event, page, details = rows[0]
    assert (visit, edition, event, page) == ("abc", "v1", "generate", "Generator")
    assert json.loads(details) == {"nx": 64, "calibrated": True}


def test_switching_off_writes_nothing(db, monkeypatch):
    monkeypatch.setenv("TRABECULAR_TRACKING", "off")
    assert ut.tracking_enabled() is False
    assert ut.log_event("generate") is False
    assert not db.exists()


def test_details_are_reduced_to_plain_values(db):
    ut.log_event("upload", name="x" * 500, shape=[10, 20, 30], blob=object())
    details = json.loads(_rows(db)[0][4])
    assert len(details["name"]) == 80
    assert details["shape"] == [10, 20, 30]
    assert details["blob"] == "object"


def test_unwritable_database_does_not_raise(tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("not a directory")
    monkeypatch.setenv("TRABECULAR_USAGE_DB", str(blocker / "usage.db"))
    assert ut.log_event("generate") is False
    assert ut.track("generate") is False


def test_summary_counts_visits_and_events(db):
    ut.log_event("page_view", visit="a", page="Home")
    ut.log_event("page_view", visit="a", page="Generator")
    ut.log_event("page_view", visit="b", page="Home")
    ut.log_event("generate", visit="a", page="Generator")
    s = ut.summary(days=1)
    assert s["visits"] == 2
    assert dict((e, n) for e, n, _ in s["by_event"]) == {"page_view": 3, "generate": 1}
    assert dict((p, v) for p, _, v in s["by_page"]) == {"Home": 2, "Generator": 1}


def test_feedback_is_stored_and_email_only_with_consent(db):
    assert ut.save_feedback(4, "run FE", "works well") is True
    assert ut.save_feedback(None, "", "missing export", email="a@b.org", may_contact=False)
    assert ut.save_feedback(2, "", "", email="c@d.org", may_contact=True)
    assert ut.save_feedback(None, "", "") is False                 # nothing to store
    rows = ut.feedback_rows(days=1)
    assert len(rows) == 3
    emails = [r[5] for r in rows]
    assert emails.count("c@d.org") == 1 and "a@b.org" not in emails
    s = ut.summary(days=1)
    assert s["feedback"]["count"] == 3 and s["feedback"]["mean_rating"] == pytest.approx(3.0)


def test_feedback_can_be_switched_off(db, monkeypatch):
    monkeypatch.setenv("TRABECULAR_FEEDBACK", "off")
    assert ut.save_feedback(5, "x", "y") is False


def test_feedback_text_is_capped(db):
    ut.save_feedback(9, "t" * 500, "m" * 5000)
    ts, page, rating, task, msg, email = ut.feedback_rows(days=1)[0]
    assert rating == 5 and len(task) == 200 and len(msg) == 2000
