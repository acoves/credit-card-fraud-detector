"""Offline model training pipeline: baselines, LightGBM, calibration, and registry."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tollgate.config import TrainingConfig, config_sha256, load_yaml_config
from tollgate.features.specs import FEATURES_FULL, FEATURES_LITE, MERCHANT_SIGNAL_NAMES
from tollgate.training.calibration import IsotonicCalibrator
from tollgate.training.dataset import build_temporal_splits
from tollgate.training.registry import ModelRegistry


def _train_lgbm(
    x_train: NDArray[np.float64],
    y_train: NDArray[np.int64],
    feature_names: list[str],
    *,
    seed: int,
    num_boost_round: int = 400,
) -> lgb.Booster:
    """Train a LightGBM binary classifier with chronological tail early stopping."""
    n = len(y_train)
    val_split = max(1, int(n * 0.90))
    x_tr, y_tr = x_train[:val_split], y_train[:val_split]
    x_va, y_va = x_train[val_split:], y_train[val_split:]

    n_pos = max(int(y_tr.sum()), 1)
    n_neg = max(len(y_tr) - n_pos, 1)
    scale_pos = min(n_neg / n_pos, 50.0)

    dtrain = lgb.Dataset(x_tr, label=y_tr, feature_name=feature_names, free_raw_data=False)
    valid_sets = [dtrain]
    valid_names = ["train"]
    if len(y_va) > 0 and len(np.unique(y_va)) == 2:
        dval = lgb.Dataset(
            x_va, label=y_va, reference=dtrain, feature_name=feature_names, free_raw_data=False
        )
        valid_sets.append(dval)
        valid_names.append("valid")

    params: dict[str, Any] = {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 30,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 1,
        "scale_pos_weight": scale_pos,
        "seed": seed,
        "verbose": -1,
        "num_threads": 4,
    }
    callbacks: list[Any] = (
        [lgb.early_stopping(stopping_rounds=30, verbose=False)] if len(valid_sets) > 1 else []
    )
    booster: lgb.Booster = lgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=valid_sets,
        valid_names=valid_names,
        callbacks=callbacks,
    )
    return booster


def _eval_summary(y_true: NDArray[np.int64], y_prob: NDArray[np.float64]) -> dict[str, float]:
    if len(np.unique(y_true)) < 2:
        return {"pr_auc": 0.0, "roc_auc": 0.5, "brier": float(brier_score_loss(y_true, y_prob))}
    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def run_training(
    *,
    config_path: Path,
    features_path: Path,
    sim_dir: Path,
    model_dir: Path = Path("artifacts/models"),
    rf_estimators: int = 200,
    num_boost_round: int = 400,
    version_override: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Train baselines + LightGBM models, calibrate on later slice, and register bundle."""
    cfg = load_yaml_config(config_path, TrainingConfig)
    cfg_hash = config_sha256(config_path)
    splits = build_temporal_splits(features_path, sim_dir, cfg)

    if splits.train.empty or splits.calibration.empty or splits.test.empty:
        msg = (
            f"Empty temporal split: train={len(splits.train)}, "
            f"cal={len(splits.calibration)}, test={len(splits.test)}"
        )
        raise ValueError(msg)

    x_tr_full = splits.train[FEATURES_FULL].to_numpy(dtype=np.float64)
    y_tr = splits.train["target"].to_numpy(dtype=np.int64)
    x_cal_full = splits.calibration[FEATURES_FULL].to_numpy(dtype=np.float64)
    y_cal = splits.calibration["target"].to_numpy(dtype=np.int64)
    x_te_full = splits.test[FEATURES_FULL].to_numpy(dtype=np.float64)
    y_te = splits.test["target"].to_numpy(dtype=np.int64)

    x_tr_lite = splits.train[FEATURES_LITE].to_numpy(dtype=np.float64)
    x_cal_lite = splits.calibration[FEATURES_LITE].to_numpy(dtype=np.float64)
    x_te_lite = splits.test[FEATURES_LITE].to_numpy(dtype=np.float64)

    # 1. Logistic Regression baseline
    lr_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(class_weight="balanced", max_iter=1000, random_state=cfg.seed),
            ),
        ]
    )
    lr_pipe.fit(x_tr_full, y_tr)
    lr_cal = IsotonicCalibrator.fit(lr_pipe.predict_proba(x_cal_full)[:, 1], y_cal)
    p_lr_test = lr_cal.predict(lr_pipe.predict_proba(x_te_full)[:, 1])

    # 2. Random Forest baseline
    rf_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=rf_estimators,
                    max_depth=16,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=cfg.seed,
                ),
            ),
        ]
    )
    rf_pipe.fit(x_tr_full, y_tr)
    rf_cal = IsotonicCalibrator.fit(rf_pipe.predict_proba(x_cal_full)[:, 1], y_cal)
    p_rf_test = rf_cal.predict(rf_pipe.predict_proba(x_te_full)[:, 1])

    # 3. LightGBM-lite (request-only features, used as Redis-unavailable fallback)
    lite_booster = _train_lgbm(
        x_tr_lite,
        y_tr,
        FEATURES_LITE,
        seed=cfg.seed,
        num_boost_round=num_boost_round,
    )
    lite_cal = IsotonicCalibrator.fit(
        np.asarray(lite_booster.predict(x_cal_lite), dtype=np.float64), y_cal
    )
    p_lite_test = lite_cal.predict(np.asarray(lite_booster.predict(x_te_lite), dtype=np.float64))

    # 4. LightGBM-full (champion candidate)
    full_booster = _train_lgbm(
        x_tr_full,
        y_tr,
        FEATURES_FULL,
        seed=cfg.seed,
        num_boost_round=num_boost_round,
    )
    full_cal = IsotonicCalibrator.fit(
        np.asarray(full_booster.predict(x_cal_full), dtype=np.float64), y_cal
    )
    p_full_test = full_cal.predict(np.asarray(full_booster.predict(x_te_full), dtype=np.float64))

    metrics = {
        "lr": _eval_summary(y_te, p_lr_test),
        "rf": _eval_summary(y_te, p_rf_test),
        "lgbm_lite": _eval_summary(y_te, p_lite_test),
        "lgbm_full": _eval_summary(y_te, p_full_test),
    }

    version = version_override or f"lgbm-{datetime.now(tz=UTC).strftime('%Y%m%d-%H%M%S')}"
    registry = ModelRegistry(model_dir)
    if registry.version_dir(version).exists() and version_override is None:
        version = f"{version}-1"

    metadata: dict[str, Any] = {
        "version": version,
        "created_at": datetime.now(tz=UTC).isoformat(),
        "seed": cfg.seed,
        "config_hash": cfg_hash,
        "splits": {
            "train_rows": len(splits.train),
            "train_frauds": int(y_tr.sum()),
            "cal_rows": len(splits.calibration),
            "cal_frauds": int(y_cal.sum()),
            "test_rows": len(splits.test),
            "test_frauds": int(y_te.sum()),
        },
        "features_full": FEATURES_FULL,
        "features_lite": FEATURES_LITE,
        "metrics": metrics,
    }

    v_dir = registry.register_bundle(
        version=version,
        full_booster=full_booster,
        full_calibrator=full_cal,
        lite_booster=lite_booster,
        lite_calibrator=lite_cal,
        metadata=metadata,
    )

    eval_cols: dict[str, Any] = {
        "transaction_id": splits.test["transaction_id"].to_numpy(),
        "event_time": pd.to_datetime(splits.test["event_time"], utc=True).to_numpy(),
        "card_id": splits.test["card_id"].to_numpy(),
        "merchant_id": splits.test["merchant_id"].to_numpy(),
        "amount": splits.test["amount"].to_numpy(dtype=np.float64),
        "card_count_60s": splits.test["card_count_60s"].to_numpy(dtype=np.float64),
        "target": y_te,
        "scenario": splits.test["scenario"].to_numpy(),
        "p_lr": p_lr_test,
        "p_rf": p_rf_test,
        "p_lgbm_lite": p_lite_test,
        "p_lgbm_full": p_full_test,
    }
    for sig in MERCHANT_SIGNAL_NAMES:
        eval_cols[sig] = splits.test[sig].to_numpy(dtype=np.float64)

    eval_df = pd.DataFrame(eval_cols)
    pq.write_table(
        pa.Table.from_pandas(eval_df, preserve_index=False), v_dir / "eval_predictions.parquet"
    )

    return version, metadata
