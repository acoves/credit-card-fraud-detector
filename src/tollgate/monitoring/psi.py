"""Quantile-binned Population Stability Index (PSI) with epsilon smoothing."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def compute_psi_splits(
    expected: NDArray[np.float64],
    *,
    n_bins: int = 10,
) -> NDArray[np.float64]:
    """Compute interior quantile split thresholds from ``expected`` reference values.

    Handles both continuous and zero-inflated discrete features cleanly by deduplicating
    quantiles and preserving a boundary above any dominant mass point at the minimum.
    """
    arr = np.asarray(expected, dtype=np.float64)
    clean = arr[np.isfinite(arr)]
    if len(clean) == 0:
        return np.empty(0, dtype=np.float64)

    grid = np.unique(np.concatenate([np.linspace(0.0, 1.0, max(n_bins, 2) + 1), [0.95, 0.99]]))
    q_vals = np.unique(np.quantile(clean, grid))

    if len(q_vals) <= 1:
        # Constant reference feature: split right at the constant to detect any shift
        return np.asarray([q_vals[0]], dtype=np.float64)

    splits = list(q_vals[1:-1])
    min_mass_frac = float(np.mean(clean <= q_vals[0]))
    if min_mass_frac > 0.25 and q_vals[0] not in splits:
        splits.insert(0, float(q_vals[0]))

    if not splits:
        splits = [float(0.5 * (q_vals[0] + q_vals[-1]))]

    return np.unique(np.asarray(splits, dtype=np.float64))


def compute_psi(
    expected: NDArray[np.float64],
    actual: NDArray[np.float64],
    *,
    n_bins: int = 10,
    eps: float = 1e-6,
    splits: NDArray[np.float64] | None = None,
) -> float:
    """Compute Population Stability Index between ``expected`` and ``actual`` 1D arrays.

    Standard interpretation: ``PSI < 0.10`` negligible drift, ``0.10-0.25`` moderate
    shift, ``PSI > 0.25`` significant distribution shift requiring attention.
    """
    exp_arr = np.asarray(expected, dtype=np.float64)
    act_arr = np.asarray(actual, dtype=np.float64)
    exp_clean = exp_arr[np.isfinite(exp_arr)]
    act_clean = act_arr[np.isfinite(act_arr)]

    if len(exp_clean) == 0 or len(act_clean) == 0:
        return 0.0

    thresholds = splits if splits is not None else compute_bin_edges_or_splits(exp_clean, n_bins)
    n_buckets = len(thresholds) + 1

    exp_idx = np.searchsorted(thresholds, exp_clean, side="right")
    act_idx = np.searchsorted(thresholds, act_clean, side="right")

    exp_counts = np.bincount(exp_idx, minlength=n_buckets).astype(np.float64)
    act_counts = np.bincount(act_idx, minlength=n_buckets).astype(np.float64)

    exp_pct = (exp_counts / float(len(exp_clean))) + eps
    act_pct = (act_counts / float(len(act_clean))) + eps
    exp_pct /= float(np.sum(exp_pct))
    act_pct /= float(np.sum(act_pct))

    psi_val = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return max(0.0, psi_val)


def compute_bin_edges_or_splits(
    expected: NDArray[np.float64],
    n_bins: int = 10,
) -> NDArray[np.float64]:
    """Alias wrapper returning interior quantile splits."""
    return compute_psi_splits(expected, n_bins=n_bins)
