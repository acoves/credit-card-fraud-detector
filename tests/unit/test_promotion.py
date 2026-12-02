"""Unit tests for shadow scorer, 5 promotion gates, dry-run, and rollback."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tollgate.config import PolicyConfig, PromotionGatesConfig, RulesConfig
from tollgate.features.specs import FEATURES_FULL, FEATURES_LITE
from tollgate.serving.runtime import ModelBundle
from tollgate.streaming.shadow import ShadowScorer
from tollgate.training.calibration import IsotonicCalibrator
from tollgate.training.promotion import evaluate_promotion_gates
from tollgate.training.registry import ModelRegistry
from tollgate.training.train import _train_lgbm


def _build_synthetic_registry_pair(
    tmp_path: Path,
) -> tuple[ModelRegistry, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(77)
    n = 600
    x = rng.normal(size=(n, len(FEATURES_FULL)))
    amounts = rng.uniform(25.0, 400.0, size=n)
    x[:, FEATURES_FULL.index("amount")] = amounts
    y_true = ((x[:, 0] + 0.8 * x[:, 1]) > 1.3).astype(np.int64)

    df = pd.DataFrame(x, columns=FEATURES_FULL)
    df["mcc"] = "5411"
    df["channel"] = "ecom"

    reg = ModelRegistry(tmp_path)

    # Weak champion using only 3 boosting rounds
    x_tr_f = x[:300]
    x_tr_l = df[FEATURES_LITE].to_numpy(dtype=np.float64)[:300]
    y_tr = y_true[:300]
    b_weak = _train_lgbm(x_tr_f, y_tr, FEATURES_FULL, seed=1, num_boost_round=3)
    c_weak = IsotonicCalibrator.fit(np.asarray(b_weak.predict(x_tr_f), dtype=np.float64), y_tr)
    bl = _train_lgbm(x_tr_l, y_tr, FEATURES_LITE, seed=1, num_boost_round=5)
    cl = IsotonicCalibrator.fit(np.asarray(bl.predict(x_tr_l), dtype=np.float64), y_tr)
    reg.register_bundle(
        version="v1-champ",
        full_booster=b_weak,
        full_calibrator=c_weak,
        lite_booster=bl,
        lite_calibrator=cl,
        metadata={"features_full": FEATURES_FULL, "features_lite": FEATURES_LITE},
        set_as_challenger=False,
    )

    # Stronger challenger using more boosting rounds
    b_strong = _train_lgbm(x_tr_f, y_tr, FEATURES_FULL, seed=2, num_boost_round=60)
    c_strong = IsotonicCalibrator.fit(
        np.asarray(b_strong.predict(x_tr_f), dtype=np.float64),
        y_tr,
    )
    reg.register_bundle(
        version="v2-chall",
        full_booster=b_strong,
        full_calibrator=c_strong,
        lite_booster=bl,
        lite_calibrator=cl,
        metadata={"features_full": FEATURES_FULL, "features_lite": FEATURES_LITE},
        set_as_challenger=True,
    )

    return reg, df.iloc[300:].reset_index(drop=True), y_true[300:]


def test_promotion_gates_enforce_thresholds_and_registry_rollback(tmp_path: Path) -> None:
    reg, eval_df, y_eval = _build_synthetic_registry_pair(tmp_path)
    champ = ModelBundle.load_version(reg, "v1-champ")
    chall = ModelBundle.load_version(reg, "v2-chall")

    policy_cfg = PolicyConfig()
    rules_cfg = RulesConfig()

    # Pass case: relaxed operational tolerances to isolate individual gate failures below
    permissive = PromotionGatesConfig(
        min_savings_lift_pct=-50.0,
        max_brier_degradation=0.5,
        max_disagreement_rate=1.0,
        max_inference_p99_ms=50.0,
        max_alert_rate_multiplier=10.0,
    )
    ok_report = evaluate_promotion_gates(
        champion=champ,
        challenger=chall,
        eval_df=eval_df,
        y_true=y_eval,
        policy_cfg=policy_cfg,
        rules_cfg=rules_cfg,
        promotion_cfg=permissive,
        measured_p99_ms=1.0,
    )
    assert ok_report.passed

    # Fail net_savings_lift
    bad_lift = evaluate_promotion_gates(
        champion=champ,
        challenger=chall,
        eval_df=eval_df,
        y_true=y_eval,
        policy_cfg=policy_cfg,
        rules_cfg=rules_cfg,
        promotion_cfg=PromotionGatesConfig(
            min_savings_lift_pct=9999.0,
            max_brier_degradation=0.5,
            max_disagreement_rate=1.0,
            max_inference_p99_ms=50.0,
            max_alert_rate_multiplier=10.0,
        ),
        measured_p99_ms=1.0,
    )
    assert not bad_lift.passed
    assert any(g.name == "net_savings_lift" and not g.passed for g in bad_lift.gates)

    # Fail inference_p99_ms
    bad_lat = evaluate_promotion_gates(
        champion=champ,
        challenger=chall,
        eval_df=eval_df,
        y_true=y_eval,
        policy_cfg=policy_cfg,
        rules_cfg=rules_cfg,
        promotion_cfg=permissive,
        measured_p99_ms=65.0,
    )
    assert not bad_lat.passed
    assert any(g.name == "inference_p99_ms" and not g.passed for g in bad_lat.gates)

    # Fail disagreement_rate
    bad_disagree = evaluate_promotion_gates(
        champion=champ,
        challenger=chall,
        eval_df=eval_df,
        y_true=y_eval,
        policy_cfg=policy_cfg,
        rules_cfg=rules_cfg,
        promotion_cfg=PromotionGatesConfig(
            min_savings_lift_pct=-50.0,
            max_brier_degradation=0.5,
            max_disagreement_rate=0.01,
            max_inference_p99_ms=50.0,
            max_alert_rate_multiplier=10.0,
        ),
        measured_p99_ms=1.0,
    )
    assert not bad_disagree.passed
    assert any(g.name == "disagreement_rate" and not g.passed for g in bad_disagree.gates)

    # Fail alert_rate_capacity
    bad_alert = evaluate_promotion_gates(
        champion=champ,
        challenger=chall,
        eval_df=eval_df,
        y_true=y_eval,
        policy_cfg=policy_cfg,
        rules_cfg=rules_cfg,
        promotion_cfg=PromotionGatesConfig(
            min_savings_lift_pct=-50.0,
            max_brier_degradation=0.5,
            max_disagreement_rate=1.0,
            max_inference_p99_ms=50.0,
            max_alert_rate_multiplier=0.05,
        ),
        measured_p99_ms=1.0,
    )
    assert not bad_alert.passed
    assert any(g.name == "alert_rate_capacity" and not g.passed for g in bad_alert.gates)

    # Fail brier_margin when weak model is tested as challenger against stronger champion
    bad_brier = evaluate_promotion_gates(
        champion=chall,
        challenger=champ,
        eval_df=eval_df,
        y_true=y_eval,
        policy_cfg=policy_cfg,
        rules_cfg=rules_cfg,
        promotion_cfg=PromotionGatesConfig(
            min_savings_lift_pct=-50.0,
            max_brier_degradation=0.001,
            max_disagreement_rate=1.0,
            max_inference_p99_ms=50.0,
            max_alert_rate_multiplier=10.0,
        ),
        measured_p99_ms=1.0,
    )
    assert not bad_brier.passed
    assert any(g.name == "brier_margin" and not g.passed for g in bad_brier.gates)

    # Verify promote & rollback cleanly update and restore registry champion
    promoted = reg.promote_challenger()
    assert promoted == "v2-chall"
    assert reg.get_champion_version() == "v2-chall"
    assert reg.get_challenger_version() is None

    restored = reg.rollback()
    assert restored == "v1-champ"
    assert reg.get_champion_version() == "v1-champ"

    with pytest.raises(ValueError, match="No previous champion"):
        reg.rollback()


def test_shadow_scorer_tracks_disagreement_and_flushes_parquet(tmp_path: Path) -> None:
    reg, eval_df, _ = _build_synthetic_registry_pair(tmp_path / "models")
    chall = ModelBundle.load_version(reg, "v2-chall")
    scorer = ShadowScorer(
        challenger=chall,
        policy_cfg=PolicyConfig(),
        out_dir=tmp_path / "shadow",
        record_metrics=False,
    )

    now_ts = int(datetime(2026, 4, 1, 12, 0, tzinfo=UTC).timestamp())
    events = []
    for i in range(5):
        row = eval_df.iloc[i]
        events.append(
            {
                "transaction_id": f"tx-shadow-{i}",
                "event_ts": now_ts + i,
                "amount": float(row["amount"]),
                "decision": "decline" if i % 2 == 0 else "approve",
                "fraud_probability": 0.9 if i % 2 == 0 else 0.01,
                "model_version": "v1-champ",
                "features": {col: float(row[col]) for col in FEATURES_FULL},
            }
        )

    files = scorer.flush_batch(events)
    assert len(files) == 1
    assert files[0].exists()
    assert scorer.total_scored == 5
    assert 0.0 <= scorer.disagreement_rate <= 1.0
