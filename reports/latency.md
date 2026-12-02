# Load Testing, Latency Optimization & Chaos Engineering Report

- **Date (UTC):** 2026-12-02 18:28:27
- **Model Version:** `lgbm-20261202-155210`
- **Hardware:** Windows AMD64 (Docker Desktop Linux container network), 16 logical CPUs
- **Load Generator:** `grafana/k6` running inside the Compose bridge network targeting `http://api:8000/v1/score`
- **Chaos Command:** `uv run python scripts/chaos.py`

## Before vs After Optimization (`steady` @ 300 req/s for 30s)

**Root cause observed before optimization:** `ModelBundle.predict_full` invoked LightGBM `pred_contrib=True` (TreeSHAP across 399 trees) with default OpenMP threading inside `asyncio.to_thread` on every request, causing severe thread-pool contention (`avg=22.22 ms`, `max=1,583.52 ms`, `419` dropped iterations, and `5,859/8,582` requests exceeding the 15 ms model timeout and degrading to fail-open).

**Optimization applied:**
- Single-threaded core booster scoring (`booster.predict(row, num_threads=1)`) evaluated directly in-thread (`~0.12 ms` p99 single-row model time) with `OMP_NUM_THREADS=1`.
- Lazy TreeSHAP (`pred_contrib=True, num_threads=1`) triggered only for high-risk scores (`fraud_probability >= 0.15`), with precomputed gain-importance non-zero feature reasons for low-risk transactions.
- Uvicorn scaled from 2 to 4 worker processes (`Dockerfile` and `docker-compose.yml`).

| Run | Requests | Throughput (req/s) | HTTP Fail Rate | Avg (ms) | p50 (ms) | p90 (ms) | p95 (ms) | Max (ms) | Degraded | Dropped Iters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `steady` (Before) | 8,582 | 285.97 | 0.00% | 22.22 | 2.20 | 9.94 | 23.76 | 1,583.52 | 5,859 | 419 |
| `steady` (After) | 9,001 | 300.00 | 0.00% | 3.89 | 3.75 | 4.98 | 5.61 | 71.81 | 597 | 0 |

## Full Post-Optimization k6 Scenarios

| Scenario | Profile | Requests | Throughput (req/s) | HTTP Fail Rate | Avg (ms) | p50 (ms) | p90 (ms) | p95 (ms) | Max (ms) | Degraded | Dropped |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `steady` | 300 req/s (30s) | 9,001 | 300.00 | 0.00% | 3.89 | 3.75 | 4.98 | 5.61 | 71.81 | 597 | 0 |
| `ramp` | 100 -> 500 req/s (30s) | 10,498 | 349.83 | 0.00% | 8.75 | 5.45 | 18.14 | 21.14 | 45.81 | 685 | 0 |
| `spike` | 100 -> 600 -> 100 req/s (30s) | 10,499 | 349.97 | 0.00% | 5.53 | 3.66 | 13.32 | 19.42 | 163.74 | 4,926 | 0 |
| `retry_storm` | 200 req/s, 50 repeated IDs (20s) | 4,001 | 200.03 | 0.00% | 1.43 | 1.32 | 2.01 | 2.34 | 7.24 | 0 | 0 |

- In `retry_storm`, Redis idempotency cache deduplicated repeated `transaction_id` bursts at `p50=1.32 ms` and `p95=2.34 ms` with `0` HTTP errors and `0` degraded responses.
- Raw k6 JSON summaries are committed under `loadtest/results/`.

## Chaos Engineering Drills (`scripts/chaos.py`)

| Drill | Verdict | Observed Behavior |
| --- | --- | --- |
| `baseline_healthy` | **PASS** | 4/4 HTTP 200, `degraded=False`, `model=lgbm-20261202-155210` |
| `redis_kill_lite_fallback` | **PASS** | 8/8 HTTP 200 with Redis stopped; `degraded=True`, `model=lgbm-20261202-155210:lite`, `redis_unavailable` reason |
| `redis_restart_recovery` | **PASS** | After Redis restart and 6s circuit-breaker cooldown: final 4/4 `degraded=False` |
| `redpanda_kill_outbox_resilience` | **PASS** | 5/5 HTTP 200 while Redpanda stopped (scored events buffered to local outbox) |

## Verbatim Live `POST /v1/score` Response Sample

Captured directly against the running Docker Compose stack (`http://localhost:8000/v1/score`):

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
