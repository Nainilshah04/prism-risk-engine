"""Smoke and rendering tests for the Phase 7 Streamlit dashboard."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[2] / "src" / "prismrisk" / "app" / "streamlit_app.py"


def test_streamlit_app_renders_offline() -> None:
    """Verify Streamlit app loads and renders all tabs without uncaught exceptions."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=30)
    at.run()

    assert not at.exception
    assert len(at.title) == 1
    assert "Prism Risk Engine" in at.title[0].value
    assert len(at.tabs) == 6
    assert len(at.metric) >= 5
