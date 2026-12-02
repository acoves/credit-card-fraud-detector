"""Declarative feature specification loader and canonical feature lists."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field

DEFAULT_SPECS_PATH = Path(__file__).with_name("specs.yaml")

DERIVED_HISTORY_FEATURES: list[str] = [
    "amount_to_card_avg_30d",
    "is_new_merchant",
    "seconds_since_last_tx",
    "km_from_last_tx",
    "speed_kmh_from_last_tx",
]

FEATURES_LITE: list[str] = [
    "amount",
    "log_amount",
    "hour_of_day",
    "is_weekend",
    "channel_code",
    "mcc_code",
]

MERCHANT_SIGNAL_NAMES: list[str] = [
    "merchant_tx_count_10m",
    "merchant_distinct_cards_10m",
]


class BucketGroupSpec(BaseModel):
    """Bucket width and associated sliding window durations (seconds)."""

    bucket_seconds: int = Field(gt=0)
    windows: list[int] = Field(min_length=1)


class FeatureSpec(BaseModel):
    """Top-level declarative feature spec loaded from specs.yaml."""

    version: int = Field(ge=1)
    entity: str
    aggregations: list[str]
    bucket_groups: list[BucketGroupSpec]

    def window_feature_names(self) -> list[str]:
        """Return ordered card window feature names matching specs.yaml."""
        names: list[str] = []
        for group in self.bucket_groups:
            for win in group.windows:
                for agg in self.aggregations:
                    names.append(f"{self.entity}_{agg}_{win}s")
        return names

    def full_feature_names(self) -> list[str]:
        """Return full ordered model input feature names."""
        return self.window_feature_names() + DERIVED_HISTORY_FEATURES + FEATURES_LITE

    def max_window_seconds(self) -> int:
        """Maximum sliding window duration across all bucket groups."""
        return max(win for group in self.bucket_groups for win in group.windows)


def load_feature_specs(path: Path = DEFAULT_SPECS_PATH) -> FeatureSpec:
    """Load and validate declarative feature definitions."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    spec = FeatureSpec.model_validate(raw)
    for group in spec.bucket_groups:
        for win in group.windows:
            if win % group.bucket_seconds != 0:
                msg = f"Window {win} must be divisible by bucket_seconds {group.bucket_seconds}"
                raise ValueError(msg)
    return spec


DEFAULT_SPEC = load_feature_specs()
WINDOW_FEATURE_NAMES: list[str] = DEFAULT_SPEC.window_feature_names()
FEATURES_FULL: list[str] = DEFAULT_SPEC.full_feature_names()
