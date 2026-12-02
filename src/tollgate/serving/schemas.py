"""Pydantic v2 request and response schemas for the scoring API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class ScoreRequest(BaseModel):
    """Incoming transaction authorization request."""

    transaction_id: str = Field(min_length=1)
    card_id: str = Field(min_length=1)
    merchant_id: str = Field(min_length=1)
    amount: float = Field(ge=0.0)
    currency: str = "EUR"
    timestamp: datetime
    lat: float | None = None
    lon: float | None = None
    channel: str | None = None
    mcc: str | None = None
    device_id: str | None = None


class ScoreResponse(BaseModel):
    """Real-time scoring decision payload."""

    decision: Literal["approve", "challenge", "decline"]
    fraud_probability: float
    expected_loss_eur: float
    reasons: list[str]
    model_version: str
    degraded: bool
    latency_ms: float
