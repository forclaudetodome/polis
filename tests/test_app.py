"""Dashboard smoke tests using Streamlit's AppTest (no browser needed)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = ["Dashboard", "Government", "Economy", "Inequality", "Scenarios", "Events & shocks", "Performance",
         "Sensitivity", "Model documentation"]


@pytest.fixture
def app():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception
    return at


def sidebar_button(at, label):
    return [b for b in at.sidebar.button if b.label == label][0]


def test_all_pages_render(app):
    for p in PAGES:
        app.sidebar.radio(key="page").set_value(p).run()
        assert not app.exception, (p, [e.value for e in app.exception])


def test_step_controls_and_restart(app):
    sidebar_button(app, "+1 quarter").click().run()
    assert app.session_state.econ.t == 1
    sidebar_button(app, "+1 year").click().run()
    assert app.session_state.econ.t == 5
    sidebar_button(app, "⟲ Restart").click().run()
    assert app.session_state.econ.t == 0


def test_run_then_pause(app):
    app.session_state.horizon = 20
    sidebar_button(app, "▶ Run").click().run()
    assert app.session_state.econ.t == 20          # AppTest follows reruns until the horizon
    assert app.session_state.running is False


def test_policy_slider_changes_economy(app):
    sidebar_button(app, "+1 quarter").click().run()
    app.sidebar.radio(key="page").set_value("Government").run()
    ss = app.session_state
    app.slider(key=f"w|{ss.ver}|Taxation|corp_tax").set_value(32.0).run()
    assert not app.exception
    assert ss.econ.policy["corp_tax"] == pytest.approx(0.32)
    assert any("Corporation tax" in e["text"] for e in ss.econ.events)
    assert ss[f"w|{ss.ver}|Labour market|employer_ni"] == ss[f"w|{ss.ver}|Taxation|employer_ni"]


def test_schedule_shock_from_events_page(app):
    app.sidebar.radio(key="page").set_value("Events & shocks").run()
    [b for b in app.button if b.label == "Schedule shock"][0].click().run()
    assert len(app.session_state.econ.manual_shocks) == 1
