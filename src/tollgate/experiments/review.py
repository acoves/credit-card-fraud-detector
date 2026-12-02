"""Daily analyst review queue prioritization under fixed capacity constraints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tollgate.config import PolicyConfig


@dataclass(frozen=True)
class ReviewSelection:
    """Indices selected for analyst review and their expected loss reduction (EUR)."""

    indices: NDArray[np.int64]
    expected_loss_reduction_eur: NDArray[np.float64]


def expected_loss_reduction_batch(
    probs: NDArray[np.float64],
    amounts: NDArray[np.float64],
    decisions: NDArray[Any],
    policy_cfg: PolicyConfig,
) -> NDArray[np.float64]:
    """Compute per-transaction expected loss reduction p * (A + F) relative to action taken.

    Flagged transactions receive positive priority:
    - ``decline`` prevents 100% of ``p * (amount + chargeback_fee)``.
    - ``challenge`` prevents ``(1 - fraud_pass_rate) * p * (amount + chargeback_fee)``.
    - ``approve`` has zero preventive reduction relative to baseline approval.
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    a = np.asarray(amounts, dtype=np.float64)
    dec = np.asarray(decisions, dtype=str)

    base_loss = p * (a + policy_cfg.chargeback_fee)
    weights = np.where(
        dec == "decline",
        1.0,
        np.where(dec == "challenge", 1.0 - policy_cfg.fraud_pass_rate, 0.0),
    )
    return weights * base_loss


def select_daily_review_queue(
    probs: NDArray[np.float64],
    amounts: NDArray[np.float64],
    decisions: NDArray[Any],
    policy_cfg: PolicyConfig,
    *,
    k: int = 50,
) -> ReviewSelection:
    """Select top-K flagged transactions ranked by descending expected loss reduction."""
    if k <= 0 or len(probs) == 0:
        return ReviewSelection(
            indices=np.empty(0, dtype=np.int64),
            expected_loss_reduction_eur=np.empty(0, dtype=np.float64),
        )

    dec = np.asarray(decisions, dtype=str)
    flagged_idx = np.flatnonzero(dec != "approve")
    if len(flagged_idx) == 0:
        return ReviewSelection(
            indices=np.empty(0, dtype=np.int64),
            expected_loss_reduction_eur=np.empty(0, dtype=np.float64),
        )

    scores = expected_loss_reduction_batch(probs, amounts, dec, policy_cfg)[flagged_idx]
    order = np.argsort(-scores, kind="mergesort")[:k]
    chosen = flagged_idx[order].astype(np.int64, copy=False)
    return ReviewSelection(
        indices=chosen,
        expected_loss_reduction_eur=scores[order].astype(np.float64, copy=False),
    )
