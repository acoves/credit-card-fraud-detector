"""Command-line interface for Tollgate."""

import typer

from tollgate import __version__

app = typer.Typer(
    name="tollgate",
    help="Tollgate real-time transaction risk engine CLI.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """Tollgate real-time transaction risk engine CLI."""


@app.command()
def version() -> None:
    """Print the installed Tollgate version."""
    typer.echo(f"tollgate {__version__}")


if __name__ == "__main__":
    app()
