# Capped Exploration & Counterfactual IPS Evaluation

- **Date (UTC):** 2026-12-02 17:36:16
- **Model Version:** `lgbm-20261202-155210`
- **Seed:** 42
- **Config Hash:** `policy:df60f80a109b,rules:8dbfbcbae27d,training:f1cd800c73b4`
- **Exploration Rule:** Approve 1.00% of declines with `amount < EUR 50.00`
- **Holdout Transactions (Days 84-120):** 409,007
- **Hardware:** Windows AMD64, 16 logical CPUs
- **Command:** `uv run tollgate experiment exploration --epsilon 0.01 --max-amount 50.0 --out reports\exploration_ips.md`

## Exploration Coverage & Direct Cost

- **Eligible declines (`amount < EUR 50.00`):** 1,421
- **Explored approvals (p=0.01):** 12
- **True frauds exposed via exploration:** 12
- **Direct exploration cost:** EUR 263.52
- **Safety-capped declines (`amount >= EUR 50.00`, p=0 excluded):** 764

## Counterfactual Net Savings (Positivity-Supported Traffic)

| Candidate Policy | Supported Tx | Observed Tx | HT-IPS Savings (EUR) | HT 95% CI | SNIPS Savings (EUR) | SNIPS 95% CI | Oracle Savings (EUR) |
| --- | ---: | ---: | ---: | --- | ---: | --- | ---: |
| `champion_logging_policy` | 408,243 | 406,834 | 254,864.52 | [235,699.24, 274,952.21] | 255,002.56 | [236,157.11, 274,527.49] | 260,030.16 |
| `relaxed_small_tx_challenge` | 408,243 | 406,834 | 253,857.48 | [236,465.68, 271,434.73] | 253,994.98 | [236,901.71, 271,310.65] | 259,067.80 |
| `stricter_high_amt_decline` | 408,243 | 406,834 | 254,063.39 | [234,273.54, 273,859.06] | 254,201.00 | [234,630.78, 273,782.05] | 259,229.03 |
| `lgbm_lite_policy` | 408,243 | 406,834 | 238,146.67 | [222,423.04, 255,533.18] | 238,275.66 | [222,734.15, 255,411.80] | 241,938.87 |
