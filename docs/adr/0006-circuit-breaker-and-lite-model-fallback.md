# ADR 0006: In-Process Circuit Breaker with Lite-Model and Fail-Open Degradation

- **Status:** Accepted
- **Date:** 2026-12-02

## Context

During a Redis outage or latency spike, retrying timed-out Redis connections on every authorization request exhausts worker concurrency and degrades payment acceptance rates.

## Decision

Enforce strict per-dependency asyncio timeouts (`REDIS_TIMEOUT_MS=10`, `MODEL_TIMEOUT_MS=15`) wrapped by a consecutive-failure `CircuitBreaker` (`failure_threshold=5`, `recovery_timeout_s=5.0`, `src/tollgate/serving/circuit.py`):
- **Redis failure / open circuit:** Fall back to `predict_lite` using the 6 request-only features (`model_version="<ver>:lite"`, `degraded=True`, reason `"redis_unavailable"`).
- **Model failure / timeout:** Fall back to deterministic amount threshold (`degraded_amount_threshold: 150.0` EUR -> `approve` below threshold, `challenge` at/above).

## Consequences

- Verified under live chaos testing: `8/8` HTTP 200 `:lite` responses while Redis is stopped, and full automatic recovery to `degraded=False` within 6s after Redis restarts.
- Prevents cascading latency failures while preserving measurable fraud protection during partial outages.
