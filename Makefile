.PHONY: lint format typecheck test parity simulate features train evaluate

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy src

test:
	uv run pytest tests/unit -q

parity:
	uv run pytest tests/parity tests/integration -q

simulate:
	uv run tollgate simulate --config configs/simulator.yaml --out data/sim

features:
	uv run tollgate build-features --sim data/sim --out data/features/features.parquet

train:
	uv run tollgate train --config configs/training.yaml --features data/features/features.parquet --sim data/sim

evaluate:
	uv run tollgate evaluate --policy configs/policy.yaml --rules configs/rules.yaml --model-dir artifacts/models --out reports/evaluation.md
