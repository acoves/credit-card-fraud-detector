# ADR 0002: Atomic Redis Lua Execution for Feature Updates and Idempotency

- **Status:** Accepted
- **Date:** 2026-12-02

## Context

Payment gateways frequently retry authorization requests under network timeouts. Performing separate Redis round-trips for idempotency checks, feature reads, and window writes creates race conditions (double-counting a transaction into its own velocity windows) and doubles network tail latency.

## Decision

Encapsulate idempotency locking (`SET NX` with `ttl=600s`), cached payload retrieval, late-event filtering (`event_ts < max_seen_ts - allowed_lateness`), sliding-window ZSET pruning/aggregation, and state mutation inside a single atomic Redis Lua script (`src/tollgate/features/lua/score_tx.lua`).

## Consequences

- Single Redis round-trip (`p50=1.32 ms`, `p95=2.34 ms` under 200 req/s `retry_storm`).
- Retried transactions never contaminate card velocity counters or produce inconsistent decisions.
- Requires keeping Lua logic deterministic and compatible with single-shard Redis/FakeRedis semantics (Redis Cluster hot-key sharding tracked in `#29`).
