"""Unit tests for daily review queue prioritization and delayed-label visibility."""

from __future__ import annotations

import numpy as np

from tollgate.config import PolicyConfig
from tollgate.experiments.feedback_loop import (
    STRATEGIES,
    run_feedback_loop_arrays,
    visible_matured_and_review_mask,
)
from tollgate.experiments.review import expected_loss_reduction_batch, select_daily_review_queue
from tollgate.features.specs import FEATURES_FULL


def test_review_queue_ranks_flagged_by_expected_loss_reduction() -> None:
    cfg = PolicyConfig()
    probs = np.array([0.8, 0.9, 0.2, 0.6], dtype=np.float64)
    amounts = np.array([100.0, 200.0, 5000.0, 150.0], dtype=np.float64)
    decisions = np.array(["decline", "challenge", "approve", "decline"])

    scores = expected_loss_reduction_batch(probs, amounts, decisions, cfg)
    assert scores[2] == 0.0
    # challenge has (1 - 0.10) * 0.9 * (200 + 20) = 178.2
    # decline[3] has 1.0 * 0.6 * (150 + 20) = 102.0
    # decline[0] has 1.0 * 0.8 * (100 + 20) = 96.0
    selection = select_daily_review_queue(probs, amounts, decisions, cfg, k=2)
    assert list(selection.indices) == [1, 3]


def test_visibility_enforces_maturity_selection_bias_and_review_lag() -> None:
    tx_day = np.array([5.0, 10.0, 20.0, 25.0], dtype=np.float64)
    # Row 1 was declined so never observed in settlement; Row 3 was declined AND reviewed on day 25
    observed_mask = np.array([True, False, True, False], dtype=bool)
    review_mask = np.array([False, False, False, True], dtype=bool)
    review_label_day = np.array([np.inf, np.inf, np.inf, 26.0], dtype=np.float64)

    matured, reviewed = visible_matured_and_review_mask(
        as_of_day=36.0,
        tx_day=tx_day,
        observed_mask=observed_mask,
        dispute_window_days=30,
        review_mask=review_mask,
        review_label_day=review_label_day,
    )
    # Row 0: 5 + 30 <= 36 -> matured
    # Row 1: declined -> excluded from matured despite age
    # Row 2: 20 + 30 > 36 -> immature
    assert list(matured) == [True, False, False, False]
    assert list(reviewed) == [False, False, False, True]

    # Before review delay completes (day 25), review label is not yet visible
    _, reviewed_early = visible_matured_and_review_mask(
        as_of_day=25.0,
        tx_day=tx_day,
        observed_mask=observed_mask,
        dispute_window_days=30,
        review_mask=review_mask,
        review_label_day=review_label_day,
    )
    assert list(reviewed_early) == [False, False, False, False]


def test_feedback_loop_runs_four_strategies_on_synthetic_data() -> None:
    rng = np.random.default_rng(7)
    n_days = 42
    per_day = 30
    n = n_days * per_day
    x = rng.normal(size=(n, len(FEATURES_FULL)))
    tx_day_int = np.repeat(np.arange(n_days), per_day).astype(np.int64)
    tx_day = tx_day_int.astype(np.float64) + 0.5
    signal = x[:, 0] + (tx_day > 28).astype(np.float64) * 0.4 * x[:, 1]
    y_true = (signal > 1.2).astype(np.int64)
    amounts = rng.uniform(20.0, 250.0, size=n)
    x[:, FEATURES_FULL.index("amount")] = amounts

    weekly_df, totals_df = run_feedback_loop_arrays(
        x=x,
        amounts=amounts,
        y_true=y_true,
        tx_day=tx_day,
        tx_day_int=tx_day_int,
        policy_cfg=PolicyConfig(),
        dispute_window_days=7,
        review_capacity_per_day=5,
        bootstrap_end_day=14,
        retrain_interval_days=7,
        feedback_window_days=14,
        num_boost_round=15,
        seed=7,
    )
    assert set(totals_df["strategy"]) == set(STRATEGIES)
    assert len(weekly_df) == 4 * len(STRATEGIES)
