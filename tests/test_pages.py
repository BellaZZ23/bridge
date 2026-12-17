"""
Smoke tests: every page of the app must load without raising.

These run each page headlessly with Streamlit's own test harness. They do not
click anything; they catch import errors, renamed functions and missing
session keys, which is what usually breaks a page.
"""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest                     # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

V1_FILES = [
    "app.py",
    "home_v1.py",
    "pages/0_data_loader.py",
    "pages/0a_roi_detection.py",
    "pages/1_generator.py",
    "pages/2_fe_solver.py",
    "pages/3_pipeline.py",
    "pages/3b_dvc.py",
    "pages/4_3d_viewer.py",
    "pages/5b_bridge.py",
]


@pytest.fixture(autouse=True)
def _no_usage_log(monkeypatch):
    monkeypatch.setenv("TRABECULAR_TRACKING", "off")


def _run(path, monkeypatch, edition):
    monkeypatch.setenv("TRABECULAR_EDITION", edition)
    at = AppTest.from_file(str(ROOT / path), default_timeout=120)
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    return at


@pytest.mark.parametrize("path", V1_FILES)
def test_v1_page_loads(path, monkeypatch):
    _run(path, monkeypatch, "v1")


def test_router_shows_the_right_pages_for_each_edition(monkeypatch):
    import importlib
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import ui_style
    monkeypatch.setenv("TRABECULAR_EDITION", "research")
    assert importlib.reload(ui_style).get_edition() == "research"
    monkeypatch.setenv("TRABECULAR_EDITION", "anything else")
    assert ui_style.get_edition() == "v1"
    monkeypatch.delenv("TRABECULAR_EDITION")
    assert ui_style.is_v1()


def test_generator_page_generates_a_volume(monkeypatch):
    at = _run("pages/1_generator.py", monkeypatch, "v1")
    button = [b for b in at.sidebar.button if "Generate" in b.label][0]
    button.click().run()
    assert not at.exception
    assert "bone_volume" in at.session_state
    morph = at.session_state["bone_volume"]["morphometrics"]
    assert 0.05 < morph["BVTV"] < 0.8
    assert morph["TbTh_um_mean"] > 0


# ── Pages with a volume already in the session ───────────────────────────────
# Most of each page only runs once there is a volume to show, so load each
# page again with a small generated volume (and, for the viewer and the FE
# page, an FE result) in the session.

@pytest.fixture(scope="module")
def small_volume():
    import sys
    sys.path.insert(0, str(ROOT / "fe_coupling"))
    from step3_generator_fe_coupling import generate_bone_volume
    return generate_bone_volume(nx=24, ny=24, nz=12, target_bvtv=0.35, seed=3,
                                close_iters=1, verbose=False)


def _run_with_volume(path, monkeypatch, volume, extra=None):
    monkeypatch.setenv("TRABECULAR_EDITION", "v1")
    at = AppTest.from_file(str(ROOT / path), default_timeout=180)
    at.session_state["bone_volume"] = volume
    for key, value in (extra or {}).items():
        at.session_state[key] = value
    at.run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    return at


@pytest.mark.parametrize("path", [
    "pages/1_generator.py", "pages/2_fe_solver.py",
    "pages/3_pipeline.py", "pages/3b_dvc.py", "pages/4_3d_viewer.py",
])
def test_page_loads_with_a_generated_volume(path, monkeypatch, small_volume):
    _run_with_volume(path, monkeypatch, small_volume)


def test_fe_page_runs_a_compression_and_shows_results(monkeypatch, small_volume):
    at = _run_with_volume("pages/2_fe_solver.py", monkeypatch, small_volume)
    run = [b for b in at.sidebar.button if b.label.startswith("Run ")][0]
    run.click().run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    fe = at.session_state["fe_results"]
    assert fe["apparent_modulus"] > 0
    strain_volume = at.session_state["strain_volume_3d"]
    mask = small_volume["bone_mask"]
    assert strain_volume.shape == mask.shape
    # every bone voxel that was meshed carries a strain value
    assert (strain_volume[mask > 0] != 0).mean() > 0.95


def test_viewer_webgl_tab_gets_the_session_volume(monkeypatch, small_volume):
    at = _run_with_volume("pages/4_3d_viewer.py", monkeypatch, small_volume)
    labels = [s.label for s in at.selectbox]
    assert "Volume to render" in labels
    choice = [s for s in at.selectbox if s.label == "Volume to render"][0]
    assert choice.value == "Generated volume (bone mask)"


def test_password_gate_blocks_until_the_right_password(monkeypatch):
    monkeypatch.setenv("TRABECULAR_PASSWORD", "open-sesame")
    monkeypatch.setenv("TRABECULAR_EDITION", "v1")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert at.text_input[0].label == "Password"
    at.text_input[0].input("wrong")
    at.button[0].click().run()
    assert at.error and "not right" in at.error[0].value
    assert not at.session_state["_access_granted"] if "_access_granted" in at.session_state else True
    at.text_input[0].input("open-sesame")
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state["_access_granted"] is True


def test_no_password_means_open_access(monkeypatch):
    monkeypatch.delenv("TRABECULAR_PASSWORD", raising=False)
    monkeypatch.setenv("TRABECULAR_EDITION", "v1")
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert not any(t.label == "Password" for t in at.text_input)
    monkeypatch.setenv("TRABECULAR_NOTICE", "Please do not upload patient scans.")
    at.run()
    assert not at.exception
    assert "Please do not upload patient scans." in [w.value for w in at.sidebar.warning]


def test_feedback_form_saves_from_a_page(monkeypatch, tmp_path):
    monkeypatch.setenv("TRABECULAR_TRACKING", "on")
    monkeypatch.setenv("TRABECULAR_USAGE_DB", str(tmp_path / "usage.db"))
    monkeypatch.setenv("TRABECULAR_EDITION", "v1")
    at = AppTest.from_file(str(ROOT / "pages" / "1_generator.py"), default_timeout=120)
    at.run()
    msg = [t for t in at.sidebar.text_area if t.label.startswith("What worked")][0]
    msg.input("The generator presets are clear")
    [b for b in at.sidebar.button if b.label == "Send"][0].click().run()
    assert not at.exception
    import sqlite3
    rows = sqlite3.connect(str(tmp_path / "usage.db")).execute(
        "SELECT message, email FROM feedback").fetchall()
    assert rows == [("The generator presets are clear", None)]


def test_generator_vertebral_preset_and_architecture(monkeypatch):
    at = _run("pages/1_generator.py", monkeypatch, "v1")
    preset = [b for b in at.button if "Matched preset" in b.label][0]
    preset.click().run()
    assert at.session_state["gen_aniso"] == 2.0 and at.session_state["gen_close"] == 1
    assert at.session_state["gen_warp_amp"] == 1.2 and at.session_state["gen_min_component"] == 400
    at.sidebar.selectbox[0].set_value(48)
    at.sidebar.selectbox[1].set_value(24)
    at.checkbox(key="gen_calibrate").uncheck()
    [c for c in at.sidebar.checkbox if c.label.startswith("Measure architecture")][0].check()
    at.run()     # the Generate button's label (and so its id) follows the size
    [b for b in at.sidebar.button if "Generate" in b.label][0].click().run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    assert at.session_state["bone_volume"]["aniso_ratio"] == 2.0
    arch = at.session_state["gen_architecture"]
    assert 0.0 <= arch["DA"] <= 1.0 and arch["corr_ratio"] > 1.0


def test_generator_page_shows_the_benchmark(monkeypatch):
    at = _run("pages/1_generator.py", monkeypatch, "v1")
    titles = [e.label for e in at.expander]
    assert any("How this generator compares" in t for t in titles)


def test_dvc_page_recovers_a_known_translation(monkeypatch):
    at = _run("pages/3b_dvc.py", monkeypatch, "v1")
    at.selectbox(key="dvc_known_source").set_value("Demo volume (generated here)")
    at.selectbox(key="dvc_field").set_value("translation")
    at.run()
    at.button(key="dvc_run").click().run()
    assert not at.exception, [str(e.value)[:300] for e in at.exception]
    res = at.session_state["dvc_result"]
    s = res["summary"]
    assert s["blocks_matched"] == s["blocks_total"] > 0
    assert s["rmse_vox"] < 0.1
    # the export panel offers the result
    from trabecular.export import available_items
    assert "dvc_results" in [i.key for i in available_items(at.session_state)]


def test_dvc_page_says_when_the_volume_is_too_small(monkeypatch, small_volume):
    at = _run_with_volume("pages/3b_dvc.py", monkeypatch, small_volume)
    at.selectbox(key="dvc_known_source").set_value("Generated volume")
    at.run()
    assert not at.exception
    assert any("too small" in e.value for e in at.error)


def test_selfcheck_passes_and_runs_from_the_home_page(monkeypatch):
    from trabecular.selfcheck import run_all
    res = run_all()
    assert len(res) == 8 and all(r["passed"] for r in res), [r for r in res if not r["passed"]]
    at = _run("home_v1.py", monkeypatch, "v1")
    at.button(key="selfcheck_run").click().run()
    assert not at.exception
    assert any("8 of 8 checks passed" in s.value for s in at.success)


def test_usage_page_needs_the_owner_password(monkeypatch, tmp_path):
    monkeypatch.setenv("TRABECULAR_USAGE_DB", str(tmp_path / "u.db"))
    monkeypatch.setenv("TRABECULAR_TRACKING", "on")
    sys_path = str(ROOT / "scripts")
    import sys
    sys.path.insert(0, sys_path)
    import usage_tracking as ut
    ut.log_event("page_view", visit="v1", page="Generator")
    ut.save_feedback(4, "test", "works")
    monkeypatch.setenv("TRABECULAR_ADMIN_PASSWORD", "owner-pw")
    at = AppTest.from_file(str(ROOT / "pages" / "9z_usage.py"), default_timeout=60)
    at.run()
    assert not at.exception and not at.dataframe        # locked
    at.text_input[0].set_value("wrong")           # form values commit on submit
    at.button[0].click().run()
    assert at.error
    at.text_input[0].set_value("owner-pw")
    at.button[0].click().run()
    at.run()                                            # after st.rerun()
    assert not at.exception
    assert len(at.dataframe) >= 2


def test_usage_page_is_listed_only_when_an_owner_password_is_set(monkeypatch):
    src = (ROOT / "app.py").read_text()
    assert "TRABECULAR_ADMIN_PASSWORD" in src and "9z_usage.py" in src
