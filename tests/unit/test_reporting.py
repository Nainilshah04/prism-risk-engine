"""Unit tests for Phase 6 HTML factsheet and chart generation."""

from pathlib import Path

from prismrisk.config import Config
from prismrisk.pipeline import run_analysis
from prismrisk.reporting.factsheet import generate_factsheet


def test_generate_self_contained_html_factsheet(tmp_path: Path) -> None:
    """Verify factsheet renders valid HTML with embedded base64 PNG charts and disclaimers."""
    cfg = Config.load("configs/demo.yaml")
    results = run_analysis(cfg, offline=True)

    out_html = tmp_path / "factsheet.html"
    saved_path = generate_factsheet(results, out_html)

    assert saved_path.exists()
    html = saved_path.read_text(encoding="utf-8")
    assert "PRISM RISK ENGINE" in html
    assert "data:image/png;base64," in html
    assert "Kupiec" in html
    assert "Walk-Forward Strategy Comparison" in html
    assert "does not constitute financial or investment advice" in html
