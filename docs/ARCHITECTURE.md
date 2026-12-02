# Tollgate Architecture

Tollgate is a real-time card transaction risk engine built around strict point-in-time feature parity, expected-cost decisioning, bounded tail latency, delayed-feedback learning, and gated shadow deployment.

## End-to-End System Topology

```mermaid
flowchart LR
    Client["Payment Gateway / Replayer / k6"] -->|POST /v1/score| API["FastAPI Scoring API\n(4 Uvicorn Workers, Lazy TreeSHAP)"]
    API -->|Stage 1 Rules| Rules["YAML Rule Engine\n(configs/rules.yaml)"]
    API <-->|Atomic Lua Script + Cache| Redis["Redis 7\n(Sorted-Set Windows + Idempotency)"]
    API -->|Stage 2 Rules + Policy| Policy["3-Action Cost Policy\n(approve / challenge / decline)"]
    API -->|Fire-and-forget + Local Outbox| Kafka["Redpanda (Kafka)\nTopic: scored_events"]
    Kafka --> Sink["Offline Parquet Sink Worker"]
    Kafka --> Merchant["Merchant Window Worker\n(10m Event-Time Aggregates)"]
    Merchant -->|Write Async Signals| Redis
    Kafka --> Shadow["Challenger Shadow Scorer"]
    Sink --> Train["DuckDB Matured Trainer\n+ Promotion Gates"]
    Train -->|model.txt + calibrator.json| Registry["Model Registry\n(Champion / Challenger + Rollback)"]
    API --> Prom["Prometheus Metrics"]
    Merchant --> Prom
    Shadow --> Prom
    Prom --> Grafana["Grafana Dashboards"]
```

## Critical Request Path (`POST /v1/score`)

Every transaction evaluation executes within strict per-dependency latency budgets (`REDIS_TIMEOUT_MS=10`, `MODEL_TIMEOUT_MS=15`):

1. **Stage-1 Request-Only Rules:** Deterministic checks defined in `configs/rules.yaml` (card blocklist, hard amount limits) run before touching external I/O.
2. **Atomic Redis Lua Store (`score_tx.lua`):** In a single round-trip guarded by an in-process `CircuitBreaker` (`failure_threshold=5`, `recovery_timeout_s=5.0`), Redis:
   - Enforces `SET NX` idempotency locking (`idem:<tx_id>`, `ttl=600s`) returning either cached JSON responses (`status="cached"`) or signaling in-flight duplicates (`status="inflight"`).
   - Evaluates exact sliding-window sums, counts, and max amounts over `60s`, `300s`, `3600s`, `86400s`, and `2592000s` strictly over `[event_ts - window, event_ts)`, discarding late out-of-order writes outside allowed lateness before reading.
   - Tracks card geo-velocity (`km_from_last_tx`, `speed_kmh_from_last_tx`), `seconds_since_last_tx`, `is_new_merchant`, and reads async merchant signals written by the merchant stream worker.
3. **Stage-2 Feature Rules & Calibrated Scoring:**
   - If Redis times out or the circuit breaker is open, Tollgate degrades gracefully to `predict_lite` using the 6 request-only features (`amount`, `log_amount`, `hour_of_day`, `is_weekend`, `channel_code`, `mcc_code`) with reason `"redis_unavailable"`.
   - On the healthy path, `ModelBundle.predict_full` runs LightGBM single-threaded (`num_threads=1`) in-process (~`0.12–0.21 ms` single-row p99), transforms raw scores via JSON-serialized `IsotonicCalibrator`, and triggers exact TreeSHAP `pred_contrib=True` lazily only on high-risk transactions (`fraud_probability >= 0.15`), returning precomputed gain-ranked non-zero reason codes for routine traffic.
   - If model inference fails or breaches timeout, Tollgate applies the configured fail-open rule (`degraded_amount_threshold: 150.0` EUR -> `"approve"` below threshold, `"challenge"` above).
4. **3-Action Expected-Cost Policy:** Given calibrated probability `p` and transaction amount `A`, `decide_one` minimizes expected EUR cost across `approve`, `challenge` (3DS friction + liability shift), and `decline` (interchange + churn).
5. **Transactional Outbox & Event Streaming:** Scored events are published asynchronously to Redpanda topic `scored_events`. Whenever Kafka is unreachable, events spool to disk (`var/outbox/`) and drain automatically once the broker recovers.

## Offline, Feedback-Loop & Governance Planes

- **Offline Parity Engine (`src/tollgate/features/offline.py`):** Computes the exact 26 `FEATURES_FULL` + 2 `MERCHANT_SIGNAL_NAMES` in strict point-in-time exclusivity using `specs.yaml`, enforced via `tests/parity/test_feature_parity.py`.
- **Label Maturity & Review Queue (`src/tollgate/training/dataset.py`, `src/tollgate/experiments/`):** DuckDB enforces `dispute_window_days=30` maturity (`event_time + 30d <= as_of`), eliminating future leakage. Feedback-loop simulations model selection bias on declines, daily `K=50` analyst review queues, Dal Pozzolo delayed+feedback ensembles, and `1%` capped `< EUR 50` exploration with HT-IPS/SNIPS counterfactual estimation.
- **Drift & Shadow Governance (`src/tollgate/monitoring/`, `src/tollgate/streaming/shadow.py`, `src/tollgate/training/promotion.py`):** Daily quantile PSI and decline-rate monitors detect attack onset (`card_testing` day 56 detected in `0` days via `alert_rate > 2x`). Out-of-process shadow scoring runs challengers passively against `scored_events`, and `tollgate promote` enforces 5 code-level gates (`net_savings_lift`, `brier_margin`, `disagreement_rate`, `inference_p99_ms`, `alert_rate_capacity`) with single-command `tollgate rollback`.
