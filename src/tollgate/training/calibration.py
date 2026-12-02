"""JSON-serializable isotonic probability calibration (zero pickles at serve time)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.isotonic import IsotonicRegression


@dataclass(frozen=True)
class IsotonicCalibrator:
    """Piecewise-linear isotonic calibrator evaluated via numpy.interp."""

    x: list[float]
    y: list[float]

    @classmethod
    def fit(
        cls,
        raw_probs: NDArray[np.float64],
        y_true: NDArray[np.int64],
    ) -> IsotonicCalibrator:
        """Fit sklearn IsotonicRegression on calibration slice and export thresholds."""
        if len(raw_probs) == 0 or len(np.unique(y_true)) < 2:
            return cls(x=[0.0, 1.0], y=[0.0, 1.0])

        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(raw_probs, y_true)
        x_vals = [float(v) for v in iso.X_thresholds_]
        y_vals = [float(v) for v in iso.y_thresholds_]
        if len(x_vals) < 2:
            base = float(y_true.mean())
            return cls(x=[0.0, 1.0], y=[base, base])
        return cls(x=x_vals, y=y_vals)

    def predict(self, raw_probs: NDArray[np.float64]) -> NDArray[np.float64]:
        """Map raw scores to calibrated probabilities."""
        probs = np.asarray(raw_probs, dtype=np.float64)
        res: NDArray[np.float64] = np.asarray(np.interp(probs, self.x, self.y), dtype=np.float64)
        return np.clip(res, 0.0, 1.0)

    def predict_one(self, raw_prob: float) -> float:
        """Calibrate a single probability scalar with minimal overhead."""
        val = float(np.interp(raw_prob, self.x, self.y))
        return min(max(val, 0.0), 1.0)

    def save(self, path: Path) -> None:
        """Persist calibrator knots to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"x": self.x, "y": self.y}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> IsotonicCalibrator:
        """Load calibrator knots from JSON."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            x=[float(v) for v in payload["x"]],
            y=[float(v) for v in payload["y"]],
        )
