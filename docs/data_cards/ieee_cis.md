# IEEE-CIS Fraud Detection Dataset

- **Source / citation:** Vesta Corporation & IEEE Computational Intelligence Society — *IEEE-CIS Fraud Detection* (Kaggle, 2019).
- **License / usage terms:** Kaggle competition terms; dataset must be downloaded directly from Kaggle after accepting competition rules and is never committed to this repository.
- **Rows, time span, fraud rate:** ~590,540 training transactions spanning ~6 months (`TransactionDT` offset in seconds); ~3.5% positive fraud rate.
- **Entity IDs available:** Partial / noisy (`card1`–`card6`, `addr1`–`addr2`, `P_emaildomain`, `R_emaildomain`, `DeviceInfo`, `id_*` identity fields). No explicit `card_id` or `customer_id` primary key.
- **How labels were produced (and what they miss):** Derived from chargeback/fraud claim outcomes on e-commerce card-not-present transactions. No explicit `label_time` is included in the public release.
- **Known leakage traps and how Tollgate handles them:**
  - *Label propagation:* Vesta propagates chargeback fraud labels across linked transactions on the same card/account once a dispute occurs. Reconstructing pseudo-user IDs without strict temporal splits leaks future fraud status backward.
  - *Time offset representation:* `TransactionDT` is a relative second offset rather than a calendar timestamp. Any split must preserve monotonic `TransactionDT` ordering.
- **Split used (always temporal) and why:** Strict temporal holdout ordered by `TransactionDT` (never random or stratified k-fold across time).
- **Features disabled for this source:** Exact geographic coordinates (`lat`, `lon`) and `label_time` are unavailable natively; pseudo-user reconstruction and offline feature exploration are tracked in Backlog issue #22.
