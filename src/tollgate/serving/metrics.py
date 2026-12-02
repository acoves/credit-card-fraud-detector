"""Prometheus metrics exposed by the Tollgate scoring service."""

from __future__ import annotations

from prometheus_client import Counter, Histogram

REQUEST_LATENCY = Histogram(
    "tollgate_request_latency_seconds",
    "End-to-end scoring request latency in seconds.",
    buckets=(
        0.001,
        0.002,
        0.003,
        0.005,
        0.008,
        0.010,
        0.015,
        0.025,
        0.035,
        0.050,
        0.075,
        0.100,
        0.250,
    ),
)

DECISIONS_TOTAL = Counter(
    "tollgate_decisions_total",
    "Count of scoring decisions returned by action.",
    labelnames=("decision",),
)

DEGRADED_TOTAL = Counter(
    "tollgate_degraded_total",
    "Count of degraded scoring decisions by reason.",
    labelnames=("reason",),
)

DUPLICATES_TOTAL = Counter(
    "tollgate_duplicates_total",
    "Count of duplicate transaction requests handled by kind.",
    labelnames=("kind",),
)

FEATURE_STALENESS = Histogram(
    "tollgate_feature_staleness_seconds",
    "Age in seconds of async merchant signals relative to event time.",
    buckets=(1.0, 5.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 3600.0),
)

LATE_EVENTS_TOTAL = Counter(
    "tollgate_late_events_total",
    "Count of stream events skipped because event_ts fell behind allowed lateness.",
)
