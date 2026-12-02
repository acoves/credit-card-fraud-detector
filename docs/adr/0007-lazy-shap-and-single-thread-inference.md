# ADR 0007: Single-Threaded Core Scoring and Lazy TreeSHAP Reason Codes

- **Status:** Accepted
- **Date:** 2026-12-02

## Context

Benchmarking `steady` load (300 req/s) revealed that calling LightGBM `pred_contrib=True` (TreeSHAP over 399 trees) with default OpenMP threads via `asyncio.to_thread` on every request saturated CPU and thread pools (`avg=22.22 ms`, `max=1,583.52 ms`, `5,859/8,582` timeout degradations). Meanwhile, raw single-row `booster.predict(..., num_threads=1)` executes in `0.051 ms` median (`0.119 ms` p99).

## Decision

Run `booster.predict(row, num_threads=1)` directly in-process with `OMP_NUM_THREADS=1` across 4 Uvicorn workers, invoke TreeSHAP `pred_contrib=True` lazily only on high-risk transactions (`fraud_probability >= 0.15`), and emit precomputed gain-ranked non-zero feature reasons for routine traffic (`src/tollgate/serving/runtime.py`).

## Consequences

- Cut `steady` average latency by `5.7x` (`22.22 ms -> 3.89 ms`, `p95=5.61 ms`, `0` dropped iterations, `0.00%` HTTP failures).
- Single-row inference p99 in promotion benchmarks improved from `6.41 ms` to `0.14–0.21 ms`, clearing the `<= 3.0 ms` gate cleanly.
