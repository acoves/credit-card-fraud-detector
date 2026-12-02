"""Runtime settings and typed YAML configuration loaders."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal, TypeVar

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

TModel = TypeVar("TModel", bound=BaseModel)


class Settings(BaseSettings):
    """Runtime service settings driven by environment variables."""

    model_config = SettingsConfigDict(env_prefix="", extra="ignore")

    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")
    kafka_bootstrap: str = Field(default="", alias="KAFKA_BOOTSTRAP")
    model_dir: Path = Field(default=Path("artifacts/models"), alias="MODEL_DIR")
    redis_timeout_ms: int = Field(default=10, ge=1, alias="REDIS_TIMEOUT_MS")
    model_timeout_ms: int = Field(default=15, ge=1, alias="MODEL_TIMEOUT_MS")
    idem_ttl_s: int = Field(default=600, ge=1, alias="IDEM_TTL_S")
    inflight_wait_ms: int = Field(default=20, ge=1, alias="INFLIGHT_WAIT_MS")
    outbox_dir: Path = Field(default=Path("var/outbox"), alias="OUTBOX_DIR")
    mlflow_tracking_uri: str = Field(default="", alias="MLFLOW_TRACKING_URI")


class DriftScheduleEntry(BaseModel):
    """Time-bounded rate entry for a fraud scenario."""

    start_day: int = Field(ge=0)
    end_day: int = Field(gt=0)
    rate: float = Field(ge=0.0)


class DelayModelConfig(BaseModel):
    """Chargeback arrival delay parameters."""

    dispute_window_days: int = Field(default=30, ge=1)
    median_days: float = Field(default=7.0, gt=0.0)
    sigma: float = Field(default=0.8, gt=0.0)
    review_delay_days: int = Field(default=1, ge=1)


class SimulatorConfig(BaseModel):
    """Transaction and attack simulator configuration."""

    seed: int = 42
    n_customers: int = Field(default=5000, ge=1)
    n_merchants: int = Field(default=800, ge=1)
    start_date: str = "2026-01-05"
    n_days: int = Field(default=120, ge=1)
    retry_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    out_of_order_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    delay: DelayModelConfig = Field(default_factory=DelayModelConfig)
    compromised_merchant: list[DriftScheduleEntry] = Field(
        default_factory=lambda: [
            DriftScheduleEntry(start_day=0, end_day=70, rate=1.0),
            DriftScheduleEntry(start_day=70, end_day=120, rate=1.5),
        ]
    )
    compromised_card: list[DriftScheduleEntry] = Field(
        default_factory=lambda: [
            DriftScheduleEntry(start_day=0, end_day=120, rate=2.0),
        ]
    )
    card_testing: list[DriftScheduleEntry] = Field(
        default_factory=lambda: [
            DriftScheduleEntry(start_day=56, end_day=84, rate=1.0),
            DriftScheduleEntry(start_day=84, end_day=120, rate=2.0),
        ]
    )


class PolicyConfig(BaseModel):
    """Three-action expected cost decision parameters."""

    chargeback_fee: float = Field(default=20.0, ge=0.0)
    margin_rate: float = Field(default=0.03, ge=0.0, le=1.0)
    churn_cost: float = Field(default=10.0, ge=0.0)
    abandonment_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    fraud_pass_rate: float = Field(default=0.10, ge=0.0, le=1.0)
    liability_shift: float = Field(default=0.80, ge=0.0, le=1.0)
    ops_fee: float = Field(default=5.0, ge=0.0)
    degraded_amount_threshold: float = Field(default=150.0, ge=0.0)


class RuleEntry(BaseModel):
    """Single deterministic rule definition."""

    name: str
    stage: Literal[1, 2]
    field: str
    operator: Literal["in", "gt", "gte", "lt", "lte"]
    value: float | list[str]
    action: Literal["approve", "challenge", "decline"]
    reason: str


class RulesConfig(BaseModel):
    """Two-stage YAML rules configuration."""

    blocked_cards: list[str] = Field(default_factory=list)
    rules: list[RuleEntry] = Field(default_factory=list)


class PromotionGatesConfig(BaseModel):
    """Thresholds required to promote a challenger model to champion."""

    min_savings_lift_pct: float = Field(default=0.0, ge=-100.0)
    max_brier_degradation: float = Field(default=0.002, ge=0.0)
    max_disagreement_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    max_inference_p99_ms: float = Field(default=3.0, gt=0.0)
    max_alert_rate_multiplier: float = Field(default=1.25, gt=0.0)


class TrainingConfig(BaseModel):
    """Offline dataset split, model training, and promotion gates."""

    seed: int = 42
    dispute_window_days: int = Field(default=30, ge=1)
    train_end_day: int = Field(default=70, ge=1)
    cal_end_day: int = Field(default=84, ge=2)
    test_end_day: int = Field(default=120, ge=3)
    promotion: PromotionGatesConfig = Field(default_factory=PromotionGatesConfig)


def load_yaml_config(path: Path, model_cls: type[TModel]) -> TModel:
    """Load and validate a YAML configuration file into a Pydantic model."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return model_cls.model_validate(raw)


def config_sha256(path: Path) -> str:
    """Compute a short deterministic hash of a config file for reproducibility."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]
