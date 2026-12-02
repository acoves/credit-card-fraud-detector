"""ULB Credit Card Fraud baseline: temporal split, in-fold resampling, calibration, and cost."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from numpy.typing import NDArray
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from tollgate.datasets.ulb import ULB_FEATURE_COLS

ResamplingStrategy = Literal["none", "class_weight", "random_undersampling", "smote"]
ModelFamily = Literal["logistic_regression", "random_forest"]


@dataclass(frozen=True)
class CostParams:
    """Two-action PSP cost parameters (approve vs decline)."""

    chargeback_fee: float = 20.0
    margin_rate: float = 0.03
    churn_cost: float = 10.0

    def threshold(self, amounts: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute amount-dependent threshold p* where cost(decline) == cost(approve)."""
        false_decline_cost = self.margin_rate * amounts + self.churn_cost
        return false_decline_cost / (amounts + self.chargeback_fee + false_decline_cost)

    def realized_cost(
        self,
        y_true: NDArray[np.int64],
        y_decline: NDArray[np.int64],
        amounts: NDArray[np.float64],
    ) -> float:
        """Total realized cost in EUR for binary approve (0) / decline (1) decisions."""
        approved_fraud = (y_decline == 0) & (y_true == 1)
        declined_legit = (y_decline == 1) & (y_true == 0)
        fraud_loss = float(np.sum(amounts[approved_fraud] + self.chargeback_fee))
        decline_loss = float(np.sum(self.margin_rate * amounts[declined_legit] + self.churn_cost))
        return fraud_loss + decline_loss


@dataclass(frozen=True)
class ExperimentResult:
    """Evaluation output for a single (model, resampling) configuration."""

    model: ModelFamily
    resampling: ResamplingStrategy
    accuracy_at_05: float
    precision_at_05: float
    recall_at_05: float
    pr_auc: float
    roc_auc: float
    brier: float
    cost_at_05_eur: float
    cost_at_optimal_eur: float
    savings_vs_always_approve_05_eur: float
    savings_vs_always_approve_cost_eur: float
    decline_rate_05: float
    decline_rate_cost: float
    y_prob: NDArray[np.float64]
    prob_true: NDArray[np.float64]
    prob_pred: NDArray[np.float64]


def temporal_split(
    df: pd.DataFrame,
    *,
    train_frac: float = 0.7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sort transactions chronologically by Time and split without shuffling."""
    ordered = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    split_idx = int(len(ordered) * train_frac)
    return ordered.iloc[:split_idx].copy(), ordered.iloc[split_idx:].copy()


def build_pipeline(
    model_family: ModelFamily,
    resampling: ResamplingStrategy,
    *,
    seed: int = 42,
    rf_estimators: int = 100,
) -> ImbPipeline:
    """Build an imbalanced-learn Pipeline so resampling occurs strictly inside fit()."""
    steps: list[tuple[str, Any]] = []
    class_weight = "balanced" if resampling == "class_weight" else None

    if model_family == "logistic_regression":
        steps.append(("scaler", StandardScaler()))

    if resampling == "random_undersampling":
        steps.append(("sampler", RandomUnderSampler(sampling_strategy=0.1, random_state=seed)))
    elif resampling == "smote":
        steps.append(("sampler", SMOTE(sampling_strategy=0.1, random_state=seed)))

    if model_family == "logistic_regression":
        clf: Any = LogisticRegression(
            max_iter=1000,
            class_weight=class_weight,
            random_state=seed,
        )
    else:
        clf = RandomForestClassifier(
            n_estimators=rf_estimators,
            min_samples_leaf=3,
            n_jobs=-1,
            class_weight=class_weight,
            random_state=seed,
        )
    steps.append(("clf", clf))
    return ImbPipeline(steps=steps)


def run_ulb_benchmark(
    df: pd.DataFrame,
    *,
    cost_params: CostParams | None = None,
    seed: int = 42,
    rf_estimators: int = 100,
    n_bins: int = 10,
) -> tuple[pd.DataFrame, list[ExperimentResult], dict[str, float]]:
    """Run all ULB baseline experiments and return summary table and detailed results."""
    params = cost_params or CostParams()
    train_df, test_df = temporal_split(df, train_frac=0.7)

    feature_cols = [c for c in ULB_FEATURE_COLS if c in df.columns]
    x_train = train_df[feature_cols].to_numpy(dtype=np.float64)
    y_train = train_df["Class"].to_numpy(dtype=np.int64)
    x_test = test_df[feature_cols].to_numpy(dtype=np.float64)
    y_test = test_df["Class"].to_numpy(dtype=np.int64)
    amounts_test = test_df["Amount"].to_numpy(dtype=np.float64)

    always_approve_pred = np.zeros_like(y_test)
    always_approve_cost = params.realized_cost(y_test, always_approve_pred, amounts_test)
    always_approve_acc = float(accuracy_score(y_test, always_approve_pred))

    baseline_info = {
        "train_rows": float(len(train_df)),
        "train_frauds": float(int(y_train.sum())),
        "test_rows": float(len(test_df)),
        "test_frauds": float(int(y_test.sum())),
        "always_approve_accuracy": always_approve_acc,
        "always_approve_cost_eur": always_approve_cost,
    }

    configs: list[tuple[ModelFamily, ResamplingStrategy]] = [
        ("logistic_regression", "none"),
        ("logistic_regression", "class_weight"),
        ("logistic_regression", "random_undersampling"),
        ("logistic_regression", "smote"),
        ("random_forest", "none"),
        ("random_forest", "class_weight"),
        ("random_forest", "random_undersampling"),
        ("random_forest", "smote"),
    ]

    results: list[ExperimentResult] = []
    thresholds = params.threshold(amounts_test)

    for family, resampling in configs:
        pipe = build_pipeline(family, resampling, seed=seed, rf_estimators=rf_estimators)
        pipe.fit(x_train, y_train)
        y_prob = pipe.predict_proba(x_test)[:, 1].astype(np.float64)

        pred_05 = (y_prob >= 0.5).astype(np.int64)
        pred_cost = (y_prob >= thresholds).astype(np.int64)

        cost_05 = params.realized_cost(y_test, pred_05, amounts_test)
        cost_opt = params.realized_cost(y_test, pred_cost, amounts_test)

        prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=n_bins, strategy="quantile")

        results.append(
            ExperimentResult(
                model=family,
                resampling=resampling,
                accuracy_at_05=float(accuracy_score(y_test, pred_05)),
                precision_at_05=float(precision_score(y_test, pred_05, zero_division=0)),
                recall_at_05=float(recall_score(y_test, pred_05, zero_division=0)),
                pr_auc=float(average_precision_score(y_test, y_prob)),
                roc_auc=float(roc_auc_score(y_test, y_prob)),
                brier=float(brier_score_loss(y_test, y_prob)),
                cost_at_05_eur=cost_05,
                cost_at_optimal_eur=cost_opt,
                savings_vs_always_approve_05_eur=always_approve_cost - cost_05,
                savings_vs_always_approve_cost_eur=always_approve_cost - cost_opt,
                decline_rate_05=float(pred_05.mean()),
                decline_rate_cost=float(pred_cost.mean()),
                y_prob=y_prob,
                prob_true=prob_true.astype(np.float64),
                prob_pred=prob_pred.astype(np.float64),
            )
        )

    rows = [
        {
            "model": r.model,
            "resampling": r.resampling,
            "accuracy@0.5": round(r.accuracy_at_05, 5),
            "precision@0.5": round(r.precision_at_05, 4),
            "recall@0.5": round(r.recall_at_05, 4),
            "pr_auc": round(r.pr_auc, 4),
            "roc_auc": round(r.roc_auc, 4),
            "brier": round(r.brier, 5),
            "cost@0.5_eur": round(r.cost_at_05_eur, 2),
            "cost@p*_eur": round(r.cost_at_optimal_eur, 2),
            "savings@0.5_eur": round(r.savings_vs_always_approve_05_eur, 2),
            "savings@p*_eur": round(r.savings_vs_always_approve_cost_eur, 2),
        }
        for r in results
    ]
    return pd.DataFrame(rows), results, baseline_info
