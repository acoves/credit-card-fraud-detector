# Tollgate — Real-Time Transaction Risk Engine

[![CI](https://github.com/acoves/credit-card-fraud-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/acoves/credit-card-fraud-detector/actions/workflows/ci.yml)
[![Docker](https://github.com/acoves/credit-card-fraud-detector/actions/workflows/docker.yml/badge.svg)](https://github.com/acoves/credit-card-fraud-detector/actions/workflows/docker.yml)
[![CodeQL](https://github.com/acoves/credit-card-fraud-detector/actions/workflows/codeql.yml/badge.svg)](https://github.com/acoves/credit-card-fraud-detector/actions/workflows/codeql.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Tollgate is an end-to-end, locally reproducible credit-card fraud risk engine built around strict online/offline point-in-time feature parity, expected-cost decisioning (`approve` / `challenge` / `decline`), resilient low-latency scoring, delayed chargeback maturity, PSI drift detection, and gated shadow challenger promotion.

## System Architecture

```mermaid
flowchart LR
    Client["Gateway / Replayer / k6"] -->|POST /v1/score| API["FastAPI Scoring API\n(4 Uvicorn Workers, Lazy TreeSHAP)"]
    API <-->|Atomic Lua Script + Cache| Redis["Redis 7\n(Sliding Windows + Idempotency)"]
    API -->|Stage 1-2 Rules + 3-Action Policy| Decision["Decision + Outbox Event"]
    Decision -->|Topic: scored_events| Redpanda["Redpanda (Kafka)"]
    Redpanda --> Sink["Offline Parquet Sink"]
    Redpanda --> Merchant["Merchant Window Worker"]
    Merchant -->|Async 10m Counters| Redis
    Redpanda --> Shadow["Shadow Challenger Worker"]
    Sink --> Trainer["DuckDB Matured Trainer\n+ 5 Promotion Gates"]
    Trainer --> Registry["Model Registry\n(Champion / Challenger + Rollback)"]
    API --> Prom["Prometheus + Grafana"]
    Merchant --> Prom
    Shadow --> Prom
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and the 9 [Architecture Decision Records](docs/adr/) for design details.

## Quickstart

### 1. Generate Data, Features, Champion Model & Offline Reports

```bash
uv sync --group dev
uv run tollgate simulate
uv run tollgate build-features
uv run tollgate train
uv run tollgate evaluate
```

### 2. Run the Real-Time Docker Compose Stack

```bash
docker compose up -d --build
curl http://localhost:8000/readyz
uv run tollgate replay --limit 2000 --rate 200
```

Live endpoints when running:
- **Scoring API:** `http://localhost:8000` (`/v1/score`, `/healthz`, `/readyz`, `/metrics`)
- **Prometheus:** `http://localhost:9090`
- **Grafana:** `http://localhost:3000` (set `GRAFANA_PORT=3001` if port `3000` is occupied)

### Sample `POST /v1/score` Response

Verbatim payload captured against the running Docker Compose stack ([`loadtest/results/sample_score.json`](loadtest/results/sample_score.json)):

```json
{
  "decision": "challenge",
  "fraud_probability": 0.5,
  "expected_loss_eur": 0.0,
  "reasons": [
    "rule:card_count_60s>10"
  ],
  "model_version": "lgbm-20261202-155210",
  "degraded": false,
  "latency_ms": 5.637
}
```

## Measured Results (`seed=42`, Hardware: Windows AMD64 / 16 Logical CPUs)

### Offline Temporal Holdout Evaluation ([`reports/evaluation.md`](reports/evaluation.md))

Evaluated on **409,007 transactions** (`11,151` frauds, `2.73%`) across Days `84–119` with 30-day label maturity enforced on train/calibration splits (`lgbm-20261202-155210`):

| Strategy | PR-AUC | ROC-AUC | Recall @ 0.5% alert | Brier | Realized Cost (EUR) | Net Savings vs Approve (EUR) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `always_approve` | — | — | — | — | 882,494.68 | 0.00 |
| `rules_only` | — | — | — | — | 878,846.07 | 3,648.61 |
| `lr` | 0.2275 | 0.6467 | 0.1621 | 0.02237 | 243,399.35 | 639,095.33 |
| `rf` | 0.2906 | 0.6605 | 0.1834 | 0.02018 | 248,039.31 | 634,455.37 |
| `lgbm_lite` | 0.0873 | 0.5895 | 0.0747 | 0.02540 | 264,964.71 | 617,529.97 |
| `lgbm_full` | 0.2847 | 0.6394 | 0.1791 | 0.02063 | 240,359.51 | **642,135.17** |

### Load Testing, Latency Optimization & Chaos Drills ([`reports/latency.md`](reports/latency.md))

Measured via `grafana/k6` on the Docker Compose network targeting `http://api:8000/v1/score` before vs after single-threaded scoring + lazy TreeSHAP + 4 Uvicorn workers:

| Scenario | Requests | Throughput (req/s) | HTTP Fail Rate | Avg (ms) | p50 (ms) | p95 (ms) | Max (ms) | Degraded | Dropped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `steady` (Before) | 8,582 | 285.97 | 0.00% | 22.22 | 2.20 | 23.76 | 1,583.52 | 5,859 | 419 |
| `steady` (After) | 9,001 | 300.00 | 0.00% | **3.89** | 3.75 | **5.61** | 71.81 | 597 | **0** |
| `ramp` (100→500 req/s) | 10,498 | 349.83 | 0.00% | 8.75 | 5.45 | 21.14 | 45.81 | 685 | 0 |
| `spike` (100→600→100) | 10,499 | 349.97 | 0.00% | 5.53 | 3.66 | 19.42 | 163.74 | 4,926 | 0 |
| `retry_storm` (50 dup IDs) | 4,001 | 200.03 | 0.00% | 1.43 | **1.32** | **2.34** | 7.24 | **0** | 0 |

Chaos verification (`uv run python scripts/chaos.py`):
- `baseline_healthy`: **PASS** (`4/4` HTTP 200, `degraded=False`)
- `redis_kill_lite_fallback`: **PASS** (`8/8` HTTP 200 with Redis stopped -> `lgbm-20261202-155210:lite`, `degraded=True`)
- `redis_restart_recovery`: **PASS** (full automatic recovery to `degraded=False` after 6s cooldown)
- `redpanda_kill_outbox_resilience`: **PASS** (`5/5` HTTP 200 while Redpanda stopped, buffered to outbox)

### Delayed Labels, Human Review & Capped Exploration ([`reports/feedback_loop.md`](reports/feedback_loop.md), [`reports/exploration_ips.md`](reports/exploration_ips.md))

Simulated weekly retraining across Days `28–119` (`1,043,418` transactions) with 30-day dispute maturity, selection bias on unreviewed declines, and `K=50`/day analyst review:

| Strategy | Declines | Challenges | Cumulative Net Savings (EUR) |
| --- | ---: | ---: | ---: |
| `matured_only` | 1,125 | 351,133 | 922,254.71 |
| `matured_plus_review` | 1,379 | 347,102 | 919,689.77 |
| `dal_pozzolo` | 1,055 | **149,624** (-57% friction) | 859,279.64 |
| `static` | 676 | 77,073 | 774,513.74 |

With `1%` capped exploration strictly below `EUR 50.00` (`12 / 1,421` eligible declines explored, direct cost **EUR 263.52**, `764` declines `>= EUR 50.00` protected), HT-IPS (`EUR 254,864.52`, 95% CI `[235,699.24, 274,952.21]`) and SNIPS (`EUR 255,002.56`) closely recover oracle net savings (`EUR 260,030.16`) on `408,243` positivity-supported holdout transactions.

### Drift Detection & Gated Promotion Recovery ([`reports/drift.md`](reports/drift.md), [`reports/drift_recovery.md`](reports/drift_recovery.md))

- **Objective Time-to-Detect:** `card_testing` onset at Day 56 triggers **`TTD = 0 days` (0.0h)** via operational hard-alert rate (`decline_rate` > 2x baseline of `0.07%`); pre-drift 30d matured Brier `0.00844` rises to `0.01594` post-reference.
- **Promotion Gate Enforcement (Days `91–119` holdout, `329,647` tx):**
  - Cold-start retrain (`post-drift-cold-v2`): `+17.85%` savings lift yet **BLOCKED** by `disagreement_rate` (`34.12% > 5.0%`) and `alert_rate_capacity` (`1.957x > 1.25x`).
  - Bounded 10-tree warm-start (`post-drift-warm-v2`): **PASSED** all 5 strict gates (`+8.67%` lift to EUR `506,084.36`, `-0.00247` Brier delta, `3.35%` disagreement, `0.144 ms` single-row p99, `1.102x` alert capacity), promoted cleanly, and verified rollback to `pre-drift-v1`.

## CLI Reference

```bash
uv run tollgate simulate                        # Run deterministic 120d transaction simulator
uv run tollgate build-features                  # Compute 26 point-in-time offline features + 2 merchant signals
uv run tollgate train                           # Train baselines + full/lite LightGBM + JSON calibrators
uv run tollgate evaluate                        # Generate PR/ROC/calibration/cost sensitivity report
uv run tollgate replay --limit 2000 --rate 200  # Replay simulated traffic into live /v1/score API
uv run tollgate worker sink                     # Redpanda scored_events -> partitioned Parquet consumer
uv run tollgate worker merchant                 # Redpanda -> Redis 10m merchant feature worker
uv run tollgate worker shadow                   # Redpanda -> challenger shadow scorer + Parquet/Prometheus
uv run tollgate experiment feedback-loop        # 4-strategy weekly delayed-label & K=50 review simulation
uv run tollgate experiment exploration          # 1% capped (<50 EUR) exploration & HT-IPS/SNIPS evaluation
uv run tollgate monitor drift                   # Quantile PSI, 30d matured Brier, and time-to-detect report
uv run tollgate promote [--dry-run]             # Enforce 5 promotion gates and promote challenger
uv run tollgate rollback                        # Restore previous champion in artifacts/models/registry.json
```

## Documentation Index

- [Architecture Overview](docs/ARCHITECTURE.md) & [ADRs](docs/adr/)
- [Model Card (`lgbm-20261202-155210`)](docs/MODEL_CARD.md)
- [Datasets & Maturity Rules](docs/DATASETS.md) and [Data Cards](docs/data_cards/)
- [Roadmap & Post-v0.1.0 Backlog](docs/ROADMAP.md)
- [CHANGELOG](CHANGELOG.md)

## License

[MIT](LICENSE)
