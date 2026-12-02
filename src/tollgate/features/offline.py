"""Vectorized point-in-time offline feature builder matching online bucket semantics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from tollgate.features.derived import (
    encode_channel,
    encode_mcc,
    haversine_km_vec,
)
from tollgate.features.specs import (
    DEFAULT_SPEC,
    FEATURES_FULL,
    MERCHANT_SIGNAL_NAMES,
    FeatureSpec,
)


def _build_log2_table(max_len: int) -> NDArray[np.int64]:
    table = np.zeros(max(max_len + 1, 2), dtype=np.int64)
    for n in range(2, len(table)):
        table[n] = table[n >> 1] + 1
    return table


def _build_sparse_table(values: NDArray[np.float64]) -> NDArray[np.float64]:
    m = len(values)
    max_k = m.bit_length()
    st = np.empty((max_k, m), dtype=np.float64)
    st[0] = values
    for k in range(1, max_k):
        span = 1 << k
        step = 1 << (k - 1)
        length = m - span + 1
        st[k, :length] = np.maximum(st[k - 1, :length], st[k - 1, step : step + length])
    return st


def _compute_card_windows(
    ts: NDArray[np.int64],
    amounts: NDArray[np.float64],
    spec: FeatureSpec,
    log2_tbl: NDArray[np.int64],
) -> dict[str, NDArray[np.float64]]:
    """Compute all bucketed sliding-window aggregations for one sorted card slice."""
    m = len(ts)
    idx = np.arange(m, dtype=np.int64)

    prefix_sum = np.empty(m + 1, dtype=np.float64)
    prefix_sum[0] = 0.0
    np.cumsum(amounts, out=prefix_sum[1:])

    need_max = "max" in spec.aggregations
    st = _build_sparse_table(amounts) if need_max else None

    out: dict[str, NDArray[np.float64]] = {}
    for group in spec.bucket_groups:
        bs = group.bucket_seconds
        cur_buckets = ts // bs
        for win in group.windows:
            n_buckets = win // bs
            start_ts = (cur_buckets - n_buckets + 1) * bs
            left = np.searchsorted(ts, start_ts, side="left")

            if "count" in spec.aggregations:
                out[f"{spec.entity}_count_{win}s"] = (idx - left + 1).astype(np.float64)
            if "sum" in spec.aggregations:
                out[f"{spec.entity}_sum_{win}s"] = prefix_sum[idx + 1] - prefix_sum[left]
            if "max" in spec.aggregations and st is not None:
                lens = idx - left + 1
                ks = log2_tbl[lens]
                right_start = idx - (1 << ks) + 1
                out[f"{spec.entity}_max_{win}s"] = np.maximum(st[ks, left], st[ks, right_start])
    return out


def _compute_merchant_signals(
    ts_sec: NDArray[np.int64],
    merchant_ids: NDArray[Any],
    card_ids: NDArray[Any],
    tx_ids: NDArray[Any],
    window_sec: int = 600,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute merchant count and distinct cards over strict prior window [t - 600, t)."""
    n = len(ts_sec)
    counts_out = np.zeros(n, dtype=np.float64)
    distinct_out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return counts_out, distinct_out

    order = np.lexsort((tx_ids, ts_sec, merchant_ids))
    m_sorted = merchant_ids[order]
    ts_sorted = ts_sec[order]
    c_sorted = card_ids[order]

    change_idx = np.flatnonzero(m_sorted[1:] != m_sorted[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [n]))

    for s, e in zip(starts, ends, strict=True):
        m_ts = ts_sorted[s:e]
        m_cards = c_sorted[s:e]
        m_len = e - s
        left = 0
        right = 0
        card_freq: dict[Any, int] = {}

        for i in range(m_len):
            t = int(m_ts[i])
            while right < m_len and int(m_ts[right]) < t:
                c_add = m_cards[right]
                card_freq[c_add] = card_freq.get(c_add, 0) + 1
                right += 1
            cutoff = t - window_sec
            while left < right and int(m_ts[left]) < cutoff:
                c_rem = m_cards[left]
                new_freq = card_freq[c_rem] - 1
                if new_freq == 0:
                    del card_freq[c_rem]
                else:
                    card_freq[c_rem] = new_freq
                left += 1

            orig_idx = order[s + i]
            counts_out[orig_idx] = float(right - left)
            distinct_out[orig_idx] = float(len(card_freq))

    return counts_out, distinct_out


def build_offline_features(
    tx_df: pd.DataFrame,
    spec: FeatureSpec = DEFAULT_SPEC,
) -> pd.DataFrame:
    """Compute point-in-time offline features aligned with online bucket semantics."""
    if tx_df.empty:
        cols = [
            "transaction_id",
            "event_time",
            "card_id",
            "merchant_id",
            *FEATURES_FULL,
            *MERCHANT_SIGNAL_NAMES,
        ]
        return pd.DataFrame(columns=cols)

    work = tx_df.copy()
    event_dt = pd.to_datetime(work["event_time"], utc=True)
    ts_sec: NDArray[np.int64] = np.asarray(
        event_dt.dt.as_unit("s").astype("int64").to_numpy(), dtype=np.int64
    )

    tx_ids = work["transaction_id"].to_numpy(dtype=object)
    card_ids = work["card_id"].fillna("__missing_card__").to_numpy(dtype=object)
    merchant_ids = work["merchant_id"].fillna("__missing_merchant__").to_numpy(dtype=object)
    amounts = work["amount"].to_numpy(dtype=np.float64)
    lats = work["lat"].to_numpy(dtype=np.float64)
    lons = work["lon"].to_numpy(dtype=np.float64)

    # Sort globally by (event_ts, transaction_id) for canonical chronological output
    global_order = np.lexsort((tx_ids, ts_sec))
    ts_sec = ts_sec[global_order]
    tx_ids = tx_ids[global_order]
    card_ids = card_ids[global_order]
    merchant_ids = merchant_ids[global_order]
    amounts = amounts[global_order]
    lats = lats[global_order]
    lons = lons[global_order]
    sorted_df = work.iloc[global_order].reset_index(drop=True)
    sorted_dt = event_dt.iloc[global_order].reset_index(drop=True)

    n = len(sorted_df)
    # Group stably by card_id while preserving (ts_sec, tx_ids) order within each card
    card_order = np.argsort(card_ids, kind="mergesort")
    c_sorted = card_ids[card_order]
    change_idx = np.flatnonzero(c_sorted[1:] != c_sorted[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [n]))
    max_card_len = int(np.max(ends - starts))
    log2_tbl = _build_log2_table(max_card_len)

    window_arrays: dict[str, NDArray[np.float64]] = {
        name: np.empty(n, dtype=np.float64) for name in spec.window_feature_names()
    }
    is_new_merchant = np.empty(n, dtype=np.float64)
    prev_ts_arr = np.full(n, -1, dtype=np.int64)
    prev_lat_arr = np.full(n, np.nan, dtype=np.float64)
    prev_lon_arr = np.full(n, np.nan, dtype=np.float64)

    for s, e in zip(starts, ends, strict=True):
        orig_indices = card_order[s:e]
        c_ts = ts_sec[orig_indices]
        c_amt = amounts[orig_indices]
        c_merch = merchant_ids[orig_indices]
        c_lat = lats[orig_indices]
        c_lon = lons[orig_indices]

        win_res = _compute_card_windows(c_ts, c_amt, spec, log2_tbl)
        for col_name, vals in win_res.items():
            window_arrays[col_name][orig_indices] = vals

        seen_merchants: set[Any] = set()
        m_len = e - s
        new_m_flags = np.empty(m_len, dtype=np.float64)
        for i in range(m_len):
            m_val = c_merch[i]
            if m_val in seen_merchants:
                new_m_flags[i] = 0.0
            else:
                seen_merchants.add(m_val)
                new_m_flags[i] = 1.0
        is_new_merchant[orig_indices] = new_m_flags

        if m_len > 1:
            prev_ts_arr[orig_indices[1:]] = c_ts[:-1]
            prev_lat_arr[orig_indices[1:]] = c_lat[:-1]
            prev_lon_arr[orig_indices[1:]] = c_lon[:-1]

    # Derived history features
    sum_30d = window_arrays["card_sum_2592000s"]
    cnt_30d = window_arrays["card_count_2592000s"]
    avg_30d = np.where(cnt_30d > 0.0, sum_30d / np.maximum(cnt_30d, 1.0), 0.0)
    amount_to_avg = np.where(avg_30d > 0.0, amounts / np.where(avg_30d > 0.0, avg_30d, 1.0), 1.0)

    has_prev = prev_ts_arr >= 0
    sec_since = np.where(has_prev, (ts_sec - prev_ts_arr).astype(np.float64), np.nan)
    km_prev = np.where(has_prev, haversine_km_vec(prev_lat_arr, prev_lon_arr, lats, lons), np.nan)
    speed_kmh = np.where(
        ~np.isnan(km_prev),
        km_prev / np.maximum(sec_since, 1.0) * 3600.0,
        np.nan,
    )

    # Request-only features (FEATURES_LITE)
    channel_codes = np.array(
        [encode_channel(ch if pd.notna(ch) else None) for ch in sorted_df["channel"]],
        dtype=np.float64,
    )
    mcc_codes = np.array(
        [encode_mcc(m if pd.notna(m) else None) for m in sorted_df["mcc"]],
        dtype=np.float64,
    )

    m_cnt_10m, m_dist_10m = _compute_merchant_signals(
        ts_sec, merchant_ids, card_ids, tx_ids, window_sec=600
    )

    data: dict[str, Any] = {
        "transaction_id": sorted_df["transaction_id"].to_numpy(),
        "event_time": sorted_dt.to_numpy(),
        "card_id": sorted_df["card_id"].to_numpy(),
        "merchant_id": sorted_df["merchant_id"].to_numpy(),
    }
    for name in spec.window_feature_names():
        data[name] = window_arrays[name]

    data["amount_to_card_avg_30d"] = amount_to_avg
    data["is_new_merchant"] = is_new_merchant
    data["seconds_since_last_tx"] = sec_since
    data["km_from_last_tx"] = km_prev
    data["speed_kmh_from_last_tx"] = speed_kmh

    data["amount"] = amounts
    data["log_amount"] = np.log1p(np.maximum(amounts, 0.0))
    data["hour_of_day"] = sorted_dt.dt.hour.to_numpy(dtype=np.float64)
    data["is_weekend"] = (sorted_dt.dt.day_of_week >= 5).to_numpy(dtype=np.float64)
    data["channel_code"] = channel_codes
    data["mcc_code"] = mcc_codes

    data["merchant_tx_count_10m"] = m_cnt_10m
    data["merchant_distinct_cards_10m"] = m_dist_10m

    return pd.DataFrame(data)


def build_features_from_sim(sim_dir: Path, out_path: Path) -> Path:
    """Read simulated transactions Parquet, build point-in-time features, and save Parquet."""
    tx_df = pq.read_table(sim_dir / "transactions.parquet").to_pandas()
    feat_df = build_offline_features(tx_df)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(feat_df, preserve_index=False)
    pq.write_table(table, out_path)
    return out_path
