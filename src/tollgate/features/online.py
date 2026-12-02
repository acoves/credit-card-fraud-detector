"""Redis Lua online feature store with atomic idempotency and response caching."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from tollgate.features.derived import (
    compute_derived_history_features,
    compute_request_only_features,
)
from tollgate.features.specs import DEFAULT_SPEC, FeatureSpec

LUA_SCRIPT_PATH = Path(__file__).with_name("lua") / "score_tx.lua"


def _decode_str(val: Any) -> str:
    if val is None or val is False:
        return ""
    if isinstance(val, bytes):
        return val.decode("utf-8")
    return str(val)


@dataclass(frozen=True)
class OnlineFetchResult:
    """Output from the atomic online store call."""

    status: Literal["new", "cached", "inflight"]
    cached_payload: str | None
    features: dict[str, float]
    merchant_asof_ts: int | None


class OnlineFeatureStore:
    """Async Redis client executing the single-roundtrip Lua feature script."""

    def __init__(
        self,
        redis_client: Any,
        *,
        spec: FeatureSpec = DEFAULT_SPEC,
        idem_ttl_s: int = 600,
        inflight_wait_ms: int = 20,
    ) -> None:
        self.redis = redis_client
        self.spec = spec
        self.idem_ttl_s = idem_ttl_s
        self.inflight_wait_ms = inflight_wait_ms
        self._lua_source = LUA_SCRIPT_PATH.read_text(encoding="utf-8")
        self._script = self.redis.register_script(self._lua_source)

        self._group_args: list[int] = []
        self._group_reads: list[tuple[int, int, list[int]]] = []
        for group in self.spec.bucket_groups:
            bs = group.bucket_seconds
            max_win = max(group.windows)
            n_read = max_win // bs
            ttl = max_win + bs
            self._group_args.extend([bs, n_read, ttl])
            self._group_reads.append((bs, n_read, list(group.windows)))

    async def fetch_and_update(
        self,
        *,
        transaction_id: str,
        event_ts: int,
        card_id: str,
        merchant_id: str,
        amount: float,
        mcc: str | None,
        channel: str | None,
        lat: float | None,
        lon: float | None,
    ) -> OnlineFetchResult:
        """Atomically check idempotency, update card buckets, and compute FEATURES_FULL."""
        keys = [
            f"resp:{transaction_id}",
            f"idem:{transaction_id}",
            f"last:{{{card_id}}}",
            f"nov:{{{card_id}}}:m",
            f"mfeat:{merchant_id}",
        ]
        argv: list[str | int | float] = [
            self.idem_ttl_s,
            event_ts,
            f"{float(amount):.6f}",
            merchant_id,
            "" if lat is None else repr(float(lat)),
            "" if lon is None else repr(float(lon)),
            card_id,
            len(self._group_reads),
            *self._group_args,
        ]

        raw = await self._script(keys=keys, args=argv)
        status = _decode_str(raw[0])
        if status == "cached":
            return OnlineFetchResult(
                status="cached",
                cached_payload=_decode_str(raw[1]),
                features={},
                merchant_asof_ts=None,
            )
        if status == "inflight":
            return OnlineFetchResult(
                status="inflight",
                cached_payload=None,
                features={},
                merchant_asof_ts=None,
            )

        prev_ts_str = _decode_str(raw[1])
        prev_lat_str = _decode_str(raw[2])
        prev_lon_str = _decode_str(raw[3])
        is_new_merchant = _decode_str(raw[4]) == "1"
        m_count = float(_decode_str(raw[5]) or "0")
        m_distinct = float(_decode_str(raw[6]) or "0")
        m_asof_str = _decode_str(raw[7])
        m_asof_ts = int(float(m_asof_str)) if m_asof_str else None

        prev_ts = int(float(prev_ts_str)) if prev_ts_str else None
        prev_lat = float(prev_lat_str) if prev_lat_str else None
        prev_lon = float(prev_lon_str) if prev_lon_str else None

        features: dict[str, float] = {}
        cursor = 8
        for bs, n_read, windows in self._group_reads:
            bucket_counts: list[float] = []
            bucket_sums: list[float] = []
            bucket_maxs: list[float] = []
            for _ in range(n_read):
                c_val = float(_decode_str(raw[cursor]) or "0")
                s_val = float(_decode_str(raw[cursor + 1]) or "0")
                m_val = float(_decode_str(raw[cursor + 2]) or "0")
                cursor += 3
                bucket_counts.append(c_val)
                bucket_sums.append(s_val)
                bucket_maxs.append(m_val)

            for win in windows:
                n_win = win // bs
                cnt = sum(bucket_counts[:n_win])
                total = sum(bucket_sums[:n_win])
                active_maxs = [bucket_maxs[idx] for idx in range(n_win) if bucket_counts[idx] > 0.0]
                win_max = max(active_maxs) if active_maxs else 0.0
                if "count" in self.spec.aggregations:
                    features[f"{self.spec.entity}_count_{win}s"] = cnt
                if "sum" in self.spec.aggregations:
                    features[f"{self.spec.entity}_sum_{win}s"] = total
                if "max" in self.spec.aggregations:
                    features[f"{self.spec.entity}_max_{win}s"] = win_max

        sum_30d = features.get("card_sum_2592000s", 0.0)
        count_30d = features.get("card_count_2592000s", 0.0)

        features.update(
            compute_derived_history_features(
                amount=amount,
                sum_30d=sum_30d,
                count_30d=count_30d,
                is_new_merchant=is_new_merchant,
                event_ts=event_ts,
                lat=lat,
                lon=lon,
                prev_ts=prev_ts,
                prev_lat=prev_lat,
                prev_lon=prev_lon,
            )
        )
        features.update(
            compute_request_only_features(
                amount=amount,
                event_ts=event_ts,
                channel=channel,
                mcc=mcc,
            )
        )
        features["merchant_tx_count_10m"] = m_count
        features["merchant_distinct_cards_10m"] = m_distinct

        return OnlineFetchResult(
            status="new",
            cached_payload=None,
            features=features,
            merchant_asof_ts=m_asof_ts,
        )

    async def cache_response(self, transaction_id: str, payload: str | bytes) -> None:
        """Store serialized scoring response under resp:<transaction_id> with idem_ttl."""
        await self.redis.set(f"resp:{transaction_id}", payload, ex=self.idem_ttl_s)

    async def wait_for_cached(self, transaction_id: str) -> str | None:
        """Poll resp:<transaction_id> every 2ms up to inflight_wait_ms."""
        deadline = time.monotonic() + (self.inflight_wait_ms / 1000.0)
        key = f"resp:{transaction_id}"
        while time.monotonic() < deadline:
            val = await self.redis.get(key)
            if val is not None:
                return _decode_str(val)
            await asyncio.sleep(0.002)
        return None
