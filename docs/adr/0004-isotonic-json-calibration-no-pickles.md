# ADR 0004: Zero-Pickle Model Artifacts with Native LightGBM and JSON Isotonic Calibration

- **Status:** Accepted
- **Date:** 2026-12-02

## Context

`pickle` and `joblib` model serialization introduces arbitrary-code-execution risk, cross-version fragility between Python/scikit-learn upgrades, and opaque artifact inspection.

## Decision

Persist LightGBM models solely in native text format (`model.txt`, `lite_model.txt`) and export `IsotonicRegression` piecewise-linear thresholds as pure JSON (`calibrator.json`, `lite_calibrator.json`) evaluated via `numpy.interp` (`src/tollgate/training/calibration.py`).

## Consequences

- Zero pickled objects loaded at serve time; artifacts are inspectable, version-stable, and portable across Python 3.12/3.13 environments.
- Calibration remains decoupled from booster training and strictly fit on out-of-time matured validation slices.
