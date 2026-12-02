.PHONY: lint format typecheck test simulate features train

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

simulate:
	uv run tollgate simulate --config configs/simulator.yaml --out data/sim

features:
	uv run tollgate build-features --sim data/sim --out data/features/features.parquet

train:
	uv run tollgate train --config configs/training.yaml --features data/features/features.parquet --sim data/sim
