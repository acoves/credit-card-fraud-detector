.PHONY: up down simulate features train evaluate replay load-test chaos lint format typecheck test parity

up:
	docker compose up -d --build

down:
	docker compose down

simulate:
	uv run tollgate simulate --config configs/simulator.yaml --out data/sim

features:
	uv run tollgate build-features --sim data/sim --out data/features/features.parquet

train:
	uv run tollgate train --config configs/training.yaml --features data/features/features.parquet --sim data/sim

evaluate:
	uv run tollgate evaluate --policy configs/policy.yaml --rules configs/rules.yaml --model-dir artifacts/models --out reports/evaluation.md

replay:
	uv run tollgate replay --sim data/sim --url http://localhost:8000 --rate 200 --duplicates 0.05 --out-of-order 0.01

load-test:
	docker compose --profile loadtest run --rm -e SCENARIO=steady k6 run /scripts/score.js

chaos:
	uv run python scripts/chaos.py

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
