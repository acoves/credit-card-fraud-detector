"""Shared derived and request-only feature logic used by both online and offline runtimes."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
from numpy.typing import NDArray

CHANNEL_VOCAB: dict[str, int] = {
    "pos": 0,
    "ecommerce": 1,
}

EARTH_RADIUS_KM = 6371.0


def haversine_km(
    lat1: float | None,
    lon1: float | None,
    lat2: float | None,
    lon2: float | None,
) -> float:
    """Compute haversine great-circle distance in km; returns NaN if any coordinate is missing."""
    if lat1 is None or lon1 is None or lat2 is None or lon2 is None:
        return math.nan
    if math.isnan(lat1) or math.isnan(lon1) or math.isnan(lat2) or math.isnan(lon2):
        return math.nan
    lat1_r = math.radians(lat1)
    lon1_r = math.radians(lon1)
    lat2_r = math.radians(lat2)
    lon2_r = math.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = math.sin(dlat / 2.0) ** 2 + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(max(math.sqrt(a), 0.0), 1.0))


def haversine_km_vec(
    lat1: NDArray[np.float64],
    lon1: NDArray[np.float64],
    lat2: NDArray[np.float64],
    lon2: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Vectorized haversine distance (km) preserving NaNs for missing coordinates."""
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    # Keep NaNs where inputs are NaN while clamping numerical precision
    valid = ~np.isnan(a)
    out = np.full(a.shape, np.nan, dtype=np.float64)
    out[valid] = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a[valid], 0.0, 1.0)))
    return out


def encode_channel(channel: str | None) -> float:
    """Map channel string to fixed integer encoding (-1.0 for unknown)."""
    if channel is None:
        return -1.0
    return float(CHANNEL_VOCAB.get(channel, -1))


def encode_mcc(mcc: str | None) -> float:
    """Convert numeric MCC string to float (-1.0 if missing/non-numeric)."""
    if mcc is None or not mcc.isdigit():
        return -1.0
    return float(int(mcc))


def compute_request_only_features(
    *,
    amount: float,
    event_ts: int,
    channel: str | None,
    mcc: str | None,
) -> dict[str, float]:
    """Compute scalar request-only features (`FEATURES_LITE`)."""
    dt = datetime.fromtimestamp(event_ts, tz=UTC)
    amt = float(amount)
    return {
        "amount": amt,
        "log_amount": math.log1p(max(amt, 0.0)),
        "hour_of_day": float(dt.hour),
        "is_weekend": 1.0 if dt.weekday() >= 5 else 0.0,
        "channel_code": encode_channel(channel),
        "mcc_code": encode_mcc(mcc),
    }


def compute_derived_history_features(
    *,
    amount: float,
    sum_30d: float,
    count_30d: float,
    is_new_merchant: bool,
    event_ts: int,
    lat: float | None,
    lon: float | None,
    prev_ts: int | None,
    prev_lat: float | None,
    prev_lon: float | None,
) -> dict[str, float]:
    """Compute scalar derived behavioral features matching the offline builder."""
    avg_30d = sum_30d / count_30d if count_30d > 0.0 else 0.0
    amt_ratio = float(amount) / avg_30d if avg_30d > 0.0 else 1.0

    if prev_ts is None:
        sec_since = math.nan
        km = math.nan
        speed = math.nan
    else:
        sec_since = float(event_ts - prev_ts)
        km = haversine_km(prev_lat, prev_lon, lat, lon)
        speed = km / max(sec_since, 1.0) * 3600.0 if not math.isnan(km) else math.nan

    return {
        "amount_to_card_avg_30d": amt_ratio,
        "is_new_merchant": 1.0 if is_new_merchant else 0.0,
        "seconds_since_last_tx": sec_since,
        "km_from_last_tx": km,
        "speed_kmh_from_last_tx": speed,
    }
