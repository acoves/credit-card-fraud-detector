# Tollgate Offline Evaluation Report

- **Command:** `uv run tollgate evaluate --policy configs\policy.yaml --rules configs\rules.yaml --model-dir artifacts\models --out reports\evaluation.md`
- **Model version:** `lgbm-20261202-155210`
- **Seed:** `42`
- **Config hashes:** train=`f1cd800c73b4`, policy=`df60f80a109b`, rules=`8dbfbcbae27d`
- **Hardware:** `AMD64 Family 25 Model 33 Stepping 2, AuthenticAMD` (16 logical CPUs)
- **Test holdout:** 409,007 transactions, 11,151 frauds (2.73%)

## Strategy Comparison

| Strategy | PR-AUC | ROC-AUC | Recall @ 0.5% alert | Brier | Alert rate | Realized cost (EUR) | Net savings (EUR) | vs Rules-only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| always_approve | — | — | — | — | 0.00% | 882,494.68 | 0.00 | -100.0% |
| rules_only | — | — | — | — | 0.04% | 878,846.07 | 3,648.61 | +0.0% |
| lr | 0.2275 | 0.6467 | 0.1621 | 0.02237 | 79.38% | 243,399.35 | 639,095.33 | +17416.2% |
| rf | 0.2906 | 0.6605 | 0.1834 | 0.02018 | 70.41% | 248,039.31 | 634,455.37 | +17289.0% |
| lgbm_lite | 0.0873 | 0.5895 | 0.0747 | 0.02540 | 85.37% | 264,964.71 | 617,529.97 | +16825.1% |
| lgbm_full | 0.2847 | 0.6394 | 0.1791 | 0.02063 | 78.69% | 240,359.51 | 642,135.17 | +17499.5% |

## Cost Sensitivity Analysis (LightGBM-Full vs Rules-Only)

| Parameter scenario | Rules-only savings (EUR) | LGBM-full savings (EUR) | Lift vs rules |
|---|---:|---:|---:|
| Baseline (F=20, C=10, l=0.8, a=0.05) | 3,648.61 | 642,135.17 | +17499.5% |
| C x 0.5 (C=5) | 3,648.61 | 748,717.59 | +20420.7% |
| C x 2.0 (C=20) | 3,648.61 | 519,773.75 | +14145.8% |
| F x 2.0 (F=40) | 6,921.81 | 868,060.18 | +12441.0% |
| l = 0.0 (no liability shift) | 3,412.11 | 610,064.64 | +17779.4% |
| l = 0.5 | 3,559.92 | 629,752.96 | +17590.1% |
| l = 1.0 (full shift) | 3,707.73 | 651,454.97 | +17470.2% |
| a = 0.02 (low 3DS friction) | 3,648.61 | 779,974.93 | +21277.3% |
| a = 0.10 (high 3DS friction) | 3,648.61 | 505,203.50 | +13746.5% |

## Plots

![PR and Calibration Curves](eval_pr_calibration.png)

![Net Savings and Sensitivity](eval_savings.png)
