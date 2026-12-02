# Feedback-Loop & Delayed Labels Experiment

- **Date (UTC):** 2026-12-02 17:31:30
- **Seed:** 42
- **Config Hash:** `policy:df60f80a109b,training:f1cd800c73b4`
- **Dispute Window:** 30 days
- **Review Capacity:** K=50/day (1-day delay)
- **Hardware:** Windows AMD64, 16 logical CPUs
- **Command:** `uv run tollgate experiment feedback-loop --features data\features\features.parquet --sim data\sim --policy configs\policy.yaml --training configs\training.yaml --out reports\feedback_loop.md --k 50`

## Attack Schedule

- Day 0: `compromised_card`
- Day 4: `compromised_merchant`
- Day 56: `card_testing`

## Cumulative Summary (Days 28-119)

| Strategy | Total Tx | Declines | Challenges | Cumulative Net Savings (EUR) |
| --- | ---: | ---: | ---: | ---: |
| `matured_only` | 1,043,418 | 1,125 | 351,133 | EUR 922,254.71 |
| `matured_plus_review` | 1,043,418 | 1,379 | 347,102 | EUR 919,689.77 |
| `dal_pozzolo` | 1,043,418 | 1,055 | 149,624 | EUR 859,279.64 |
| `static` | 1,043,418 | 676 | 77,073 | EUR 774,513.74 |

## Weekly Net Savings Breakdown (EUR)

| Week Start Day | `static` | `matured_only` | `matured_plus_review` | `dal_pozzolo` |
| ---: | ---: | ---: | ---: | ---: |
| 28 | 17,046.11 | 17,046.11 | 17,046.11 | 17,046.11 |
| 35 | 19,153.99 | 10,588.35 | 13,777.68 | 13,878.08 |
| 42 | 17,767.83 | 15,725.77 | 18,352.83 | 15,853.35 |
| 49 | 16,600.65 | 18,507.53 | 18,357.43 | 18,561.86 |
| 56 | 61,679.87 | 65,879.03 | 65,718.13 | 66,358.62 |
| 63 | 52,386.59 | 56,246.64 | 56,664.78 | 54,378.73 |
| 70 | 66,795.35 | 73,296.45 | 71,155.15 | 71,820.36 |
| 77 | 72,138.29 | 84,152.22 | 81,806.54 | 80,139.37 |
| 84 | 62,040.42 | 77,040.19 | 75,893.76 | 71,239.91 |
| 91 | 86,481.66 | 110,584.47 | 107,558.59 | 103,147.49 |
| 98 | 87,116.60 | 110,631.58 | 110,985.07 | 97,652.49 |
| 105 | 92,911.45 | 121,964.91 | 122,478.08 | 105,584.48 |
| 112 | 111,652.76 | 146,164.71 | 145,233.90 | 130,759.05 |
| 119 | 10,742.17 | 14,426.75 | 14,661.71 | 12,859.75 |

## Weekly Savings Timeline

![Feedback-Loop Weekly Net Savings](feedback_loop_savings.png)
