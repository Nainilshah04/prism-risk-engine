"""Unit tests for Prism Risk Engine Typer CLI."""

from pathlib import Path

from typer.testing import CliRunner

from prismrisk.cli import app

runner = CliRunner()


def test_cli_check_data_offline() -> None:
    """Test 'prismrisk check-data --offline' command."""
    result = runner.invoke(app, ["check-data", "--config", "configs/demo.yaml", "--offline"])
    assert result.exit_code == 0
    assert "Prism Risk Engine" in result.output
    assert "Data Integrity Check: PASSED" in result.output
    assert "equity" in result.output


def test_cli_run() -> None:
    """Test 'prismrisk run --offline' command for strategy comparison."""
    result = runner.invoke(app, ["run", "--config", "configs/demo.yaml", "--offline"])
    assert result.exit_code == 0
    assert "Walk-Forward Strategy Comparison Table" in result.output
    assert "Equal" in result.output
    assert "Parity" in result.output
    assert "Sharpe" in result.output
    assert "Methodological Note on Max Sharpe Stability" in result.output


def test_cli_report_generates_factsheet(tmp_path: Path) -> None:
    """Test 'prismrisk report --offline' generates self-contained HTML factsheet."""
    out_file = tmp_path / "test_factsheet.html"
    result = runner.invoke(
        app,
        ["report", "--config", "configs/demo.yaml", "--offline", "--output", str(out_file)],
    )
    assert result.exit_code == 0
    assert "HTML Factsheet generated:" in result.output
    assert out_file.exists()


def test_cli_app_dry_run() -> None:
    """Test 'prismrisk app --dry-run' command."""
    res_app = runner.invoke(app, ["app", "--dry-run"])
    assert res_app.exit_code == 0
    assert "streamlit" in res_app.output
