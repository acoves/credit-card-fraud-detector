# Contributing to Tollgate

Thank you for your interest in contributing to Tollgate.

## Development Setup

Tollgate uses [uv](https://docs.astral.sh/uv/) for dependency management and Python 3.11+ (3.12/3.13 tested in CI).

```bash
git clone https://github.com/acoves/credit-card-fraud-detector.git
cd credit-card-fraud-detector
uv sync --group dev
```

Verify the environment:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest tests/unit
```

## Branching Model

Tollgate follows a structured multi-branch workflow:

- `main`: stable, released milestone snapshots only. Updated exclusively via release pull requests from `develop` at the completion of each milestone.
- `develop`: default integration branch where completed features, fixes, and experiments land.
- Feature branches (`feat/<issue>-<slug>`, `fix/<issue>-<slug>`, `docs/<issue>-<slug>`, `ci/<issue>-<slug>`, `test/<issue>-<slug>`): always branched off `develop` and merged back into `develop` via **merge commits** (`--merge`) once all required CI checks pass. Feature branches are preserved in repository history rather than deleted on merge.

### Workflow

1. Pick an open issue or file a new one using the issue templates.
2. Create a branch from `develop` following `<type>/<issue-number>-<short-slug>` (e.g., `feat/6-feature-specs`, `fix/12-parity-edge-case`, `docs/20-adrs`).
3. Follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `ci:`, `test:`, `chore:`, `refactor:`).
4. Ensure all checks pass locally (`ruff`, `mypy`, `pytest`).
5. Open a Pull Request targeting `develop` and referencing the issue (`Closes #N`). All required CI checks must be green before merging with a merge commit.

## Pre-commit Hooks

Optionally install pre-commit hooks:

```bash
uv tool install pre-commit
pre-commit install
```

## Dependency Updates

Dependency updates are managed manually by maintainers rather than automated bots. To upgrade a dependency and regenerate `uv.lock`, open a regular pull request with:

```bash
uv lock --upgrade-package <package-name>
uv sync --frozen --group dev
```

