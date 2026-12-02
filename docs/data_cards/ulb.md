# ULB Credit Card Fraud Dataset

- **Source / citation:** Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE SSCI; Machine Learning Group — ULB, Kaggle Credit Card Fraud Detection (`creditcard.csv`).
- **License / usage terms:** DbCL v1.0 (Open Data Commons Database License); public benchmark dataset for fraud detection research.
- **Rows, time span, fraud rate:** 284,807 transactions over 2 days (172,792 seconds); 492 frauds (0.1727%).
- **Entity IDs available:** None. All entity identifiers (`card_id`, `customer_id`, `merchant_id`) are absent.
- **How labels were produced (and what they miss):** Ground-truth binary `Class` labels collected from European cardholders in September 2013. No `label_time` or dispute-window delay metadata is provided, and rejected/unapproved transactions are absent.
- **Known leakage traps and how Tollgate handles them:**
  - *Resampling before splitting:* applying SMOTE or undersampling before splitting leaks synthetic test information. Tollgate wraps all resampling strictly inside `imblearn.pipeline.Pipeline` during `.fit()`.
  - *Random splits:* random splits mix adjacent minutes from the same attack burst. Tollgate uses a strict chronological 70/30 split sorted by `Time`.
  - *Accuracy trap & uncalibrated thresholds:* accuracy is 99.87% for an always-approve classifier on the test slice. Tollgate evaluates PR-AUC, Brier score, reliability diagrams, and amount-aware cost savings.
- **Split used (always temporal) and why:** Chronological 70% train (199,364 rows, 384 frauds) / 30% test (85,443 rows, 108 frauds) sorted by `Time`.
- **Features disabled for this source:** All velocity, monetary, novelty, geographic, and merchant behavioral features (`V1`–`V28` are anonymized PCA projections). Used exclusively for the M0 tabular baseline (`notebooks/00_ulb_baseline.ipynb`).
