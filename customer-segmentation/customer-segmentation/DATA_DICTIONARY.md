# Data dictionary

Source of the definitions: the project brief (*Machine Learning Project 1 – Customer Segmentation for Marketing Optimization*); the definition column below repeats the brief's wording.
The remaining columns describe what was **observed in the data** (8,500 rows × 18 columns; the CSV and Excel versions are identical).

## Input variables

| Variable | Definition in the brief | Type | Missing | min / median / max | Used for clustering? | Preprocessing | Observed notes |
|---|---|---|---|---|---|---|---|
| `customer_id` | ID of the credit card holder | text | 0 | 8,500 unique values | ID – excluded | – | Unique (0 duplicates). Identifier only; never used as a feature. |
| `balance_account` | balance remaining in the account after 6 months | float64 | 0 | 0.00 / 869.05 / 19,043.14 | yes | log(1+x) → z-score | 219 customers have a balance above their credit limit (kept). |
| `purchases_amount` | total amount of purchases | float64 | 0 | 0.00 / 360.00 / 49,039.57 | no (profiled only) | – | Equals `full_purchases` + `installments` in 99.8% of rows → redundant → not used for clustering (profiled only). |
| `paid_advance` | number of transactions made with cash advance | float64 | 0 | 0.00 / 0.00 / 47,137.21 | yes | log(1+x) → z-score | **Definition mismatch.** Values range up to 47,137 (a count this large would be implausible; `nr_cash_advances` max is 123), and it is > 0 in exactly the same rows as `nr_cash_advances`. Treated as a cash-advance *amount*. To be confirmed with the lecturer. |
| `full_purchases` | maximum purchase amount paid in full | float64 | 0 | 0.00 / 37.40 / 40,761.25 | yes | log(1+x) → z-score | **Definition mismatch.** `purchases_amount` = `full_purchases` + `installments` in all but 18 rows, so it behaves like a *total* of purchases paid in full rather than a maximum. Treated as such. To be confirmed with the lecturer. |
| `balance_frequency_update` | frequency of balance updates (0–1) | float64 | 0 | 0.00 / 1.00 / 1.00 | yes | z-score |  |
| `installments` | amount of purchases done in installments | float64 | 0 | 0.00 / 89.00 / 22,500.00 | yes | log(1+x) → z-score |  |
| `purchases_frequency` | frequency of purchases (0–1) | float64 | 0 | 0.00 / 0.50 / 1.00 | yes | z-score |  |
| `full_purchases_frequency` | frequency of full-payment purchases (0–1) | float64 | 0 | 0.00 / 0.08 / 1.00 | yes | z-score |  |
| `purchases_installments_frequency` | frequency of installment purchases (0–1) | float64 | 0 | 0.00 / 0.17 / 1.00 | no (profiled only) | – | r = 0.86 with `purchases_frequency` → not used for clustering (profiled only). |
| `cash_advance_frequency` | frequency of cash advances | float64 | 0 | 0.00 / 0.00 / 1.50 | yes | z-score | The brief gives no range; 8 rows exceed 1 (max 1.5). Kept unchanged. |
| `nr_cash_advances` | number of cash advance transactions | int64 | 0 | 0.00 / 0.00 / 123.00 | no (profiled only) | – | r = 0.80 with `cash_advance_frequency` → not used for clustering (profiled only). |
| `nr_purchases` | number of purchase transactions | int64 | 0 | 0.00 / 7.00 / 358.00 | yes | log(1+x) → z-score |  |
| `credit_limit` | customer credit limit | float64 | 1 | 50.00 / 3,000.00 / 30,000.00 | yes | median imputation → log(1+x) → z-score | 1 missing value → median imputation. |
| `fixed_rate_period` | duration of fixed interest rate (months) | int64 | 0 | 6.00 / 12.00 / 12.00 | no (profiled only) | – | 84.6% of customers have 12 months; almost constant → not used for clustering (profiled only). |
| `payments` | total payments made | float64 | 0 | 0.00 / 851.15 / 50,721.48 | yes | log(1+x) → z-score | 227 customers have 0 payments. |
| `min_payments` | minimum payments made | float64 | 298 | 0.02 / 310.40 / 76,406.21 | yes | median imputation → log(1+x) → z-score | 298 missing (3.5%); 227 of them have `payments` = 0 → median imputation. |
| `full_payment_prc` | percentage of full payments | float64 | 0 | 0.00 / 0.00 / 1.00 | yes | z-score | Called a percentage in the brief, but stored as a fraction between 0 and 1. |

**Clustering input (13 features):** `balance_account`, `balance_frequency_update`, `full_purchases`, `installments`, `purchases_frequency`, `full_purchases_frequency`, `nr_purchases`, `paid_advance`, `cash_advance_frequency`, `credit_limit`, `payments`, `min_payments`, `full_payment_prc`.
**Not used for clustering but used for profiling:** `purchases_amount`, `purchases_installments_frequency`, `nr_cash_advances`, `fixed_rate_period`.

### Why the log transform was applied to 8 variables
`balance_account`, `full_purchases`, `installments`, `paid_advance`, `nr_purchases`, `credit_limit`, `payments`, `min_payments` are non-negative and strongly right-skewed (see the notebook, Section 3.3).
Variables bounded in [0, 1] were only standardised.

## Output files

| File | Content |
|---|---|
| `outputs/evaluation_metrics.csv` | One row per method (`kmeans`, `ward`) and number of clusters K = 2…10: `inertia` (K-Means only), `silhouette`, `davies_bouldin`, `calinski_harabasz`. |
| `outputs/cluster_profiles.csv` | One row per final cluster: `cluster`, `cluster_name`, `size`, `pct_of_customers`, then `mean_<variable>` and `median_<variable>` for each of the 17 numeric variables (original units, missing values ignored). |
| `outputs/customer_segments.csv` | `customer_id`, `cluster`, `cluster_name` for every customer. **Contains identifiers; excluded from Git.** |
| `outputs/figures/*.png` | Figures generated by the notebook (numbered in the order of the analysis). |

Derived variables: `cluster` (0…3, numbered by decreasing cluster size) and `cluster_name` (business label assigned after inspecting the profiles).
