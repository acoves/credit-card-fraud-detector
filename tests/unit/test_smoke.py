"""Smoke tests for package metadata and CLI entry point."""

from typer.testing import CliRunner

from tollgate import __version__
from tollgate.cli import app


def test_version_string() -> None:
    assert __version__ == "0.1.0"


def test_cli_version() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "tollgate 0.1.0" in result.stdout
