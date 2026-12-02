"""Canonical data schemas shared across simulator, offline training, and online serving."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import pyarrow as pa


def ensure_utc_seconds(dt: datetime) -> datetime:
    """Normalize a datetime to UTC at integer second resolution."""
    dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return dt.replace(microsecond=0)


def to_epoch_seconds(dt: datetime) -> int:
    """Convert a datetime to integer UTC epoch seconds."""
    return int(ensure_utc_seconds(dt).timestamp())


@dataclass(frozen=True)
class Transaction:
    """Canonical transaction record."""

    transaction_id: str
    event_time: datetime
    card_id: str | None
    customer_id: str | None
    merchant_id: str | None
    mcc: str | None
    amount: float
    currency: str
    channel: str | None
    lat: float | None
    lon: float | None
    device_id: str | None
    source_dataset: str


@dataclass(frozen=True)
class Label:
    """Delayed ground-truth or analyst review label."""

    transaction_id: str
    is_fraud: bool
    label_time: datetime
    label_source: str  # "chargeback" | "review" | "dataset"


@dataclass(frozen=True)
class TruthRecord:
    """Ground-truth simulation label and scenario tag kept separate from delayed labels."""

    transaction_id: str
    is_fraud: bool
    scenario: str


@dataclass(frozen=True)
class AttackWindow:
    """Realized attack interval for time-to-detect evaluation."""

    scenario: str
    entity_id: str
    start_time: datetime
    end_time: datetime
    rate: float


TRANSACTIONS_ARROW_SCHEMA = pa.schema(
    [
        pa.field("transaction_id", pa.string(), nullable=False),
        pa.field("event_time", pa.timestamp("s", tz="UTC"), nullable=False),
        pa.field("card_id", pa.string(), nullable=True),
        pa.field("customer_id", pa.string(), nullable=True),
        pa.field("merchant_id", pa.string(), nullable=True),
        pa.field("mcc", pa.string(), nullable=True),
        pa.field("amount", pa.float64(), nullable=False),
        pa.field("currency", pa.string(), nullable=False),
        pa.field("channel", pa.string(), nullable=True),
        pa.field("lat", pa.float64(), nullable=True),
        pa.field("lon", pa.float64(), nullable=True),
        pa.field("device_id", pa.string(), nullable=True),
        pa.field("source_dataset", pa.string(), nullable=False),
    ]
)

LABELS_ARROW_SCHEMA = pa.schema(
    [
        pa.field("transaction_id", pa.string(), nullable=False),
        pa.field("is_fraud", pa.bool_(), nullable=False),
        pa.field("label_time", pa.timestamp("s", tz="UTC"), nullable=False),
        pa.field("label_source", pa.string(), nullable=False),
    ]
)

TRUTH_ARROW_SCHEMA = pa.schema(
    [
        pa.field("transaction_id", pa.string(), nullable=False),
        pa.field("is_fraud", pa.bool_(), nullable=False),
        pa.field("scenario", pa.string(), nullable=False),
    ]
)

ATTACKS_ARROW_SCHEMA = pa.schema(
    [
        pa.field("scenario", pa.string(), nullable=False),
        pa.field("entity_id", pa.string(), nullable=False),
        pa.field("start_time", pa.timestamp("s", tz="UTC"), nullable=False),
        pa.field("end_time", pa.timestamp("s", tz="UTC"), nullable=False),
        pa.field("rate", pa.float64(), nullable=False),
    ]
)
