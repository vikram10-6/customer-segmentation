# Customer Segmentation for Marketing Optimization

Unsupervised segmentation of **8,500 credit-card customers** from six months of behaviour (K-Means, with hierarchical clustering as a cross-check), with
business descriptions of each segment and test-ready marketing recommendations. University project, *Machine Learning – Project 1*.

> **Data are not included.** See [`data/README.md`](data/README.md) for how to obtain the dataset and why it is not published here.

## Business problem
A credit-card company wants to make its marketing campaigns more targeted. Instead of one campaign for everybody, the customer base should be divided into groups that behave
similarly, so that each group can receive a message and offer that fit how its customers use the card. The project asks which such groups exist in the data and what they imply for marketing.
The analysis is exploratory: there is no ground-truth segmentation, so the result is judged by internal metrics, stability and business interpretability.

## Dataset
* 8,500 customers × 18 columns: an identifier, 17 numeric behaviour/account variables (balances, purchases, instalments, cash advances, payments, frequencies, credit limit, fixed-rate period).
* Definitions are in [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md). Two definitions of the brief do not match how the data behave (`paid_advance`, `full_purchases`); this is documented there and in the limitations.
* Data quality: no duplicates; `credit_limit` has 1 missing value and `min_payments` 298 (3.5%, of which 227 are customers with zero payments). The CSV and Excel files are identical.

## Methodology
1. **EDA** – distributions, outliers (Tukey rule), correlations, spending / payment / cash-advance behaviour.
2. **Preprocessing** (every choice is justified in the notebook, Section 3)
   * `customer_id` removed from the features.
   * Median imputation for `credit_limit` and `min_payments` (robust to heavy tails; deleting rows would remove a specific behaviour group).
   * Outliers **kept** (they are the high-value customers, not errors); their leverage is reduced with **log(1 + x)** on 8 skewed amount/count variables.
   * **Feature selection:** 4 redundant or near-constant variables excluded from clustering (`purchases_amount`, `purchases_installments_frequency`, `nr_cash_advances`, `fixed_rate_period`), but still used for profiling → 13 clustering features.
   * **Standardisation** (z-score) so that no variable dominates because of its units.
3. **Clustering** – K-Means (K = 2…10, `n_init = 20`, seed 42) evaluated by inertia (elbow), silhouette, Davies–Bouldin and Calinski–Harabasz; Ward hierarchical clustering as comparison.
4. **Model selection** – metrics + per-cluster cohesion + stability (seed and subsample) + business interpretability. Final model: **K-Means, K = 4**.
5. **Profiling and recommendations** – size, mean/median behaviour, repayment and cash-advance behaviour for each segment.

## Results

### Model comparison (scaled feature matrix, 13 features)
| K | Inertia (K-Means) | Silhouette (K-Means) | Davies–Bouldin (K-Means) | Calinski–Harabasz (K-Means) | Silhouette (Ward) | Davies–Bouldin (Ward) | Calinski–Harabasz (Ward) |
|---|---|---|---|---|---|---|---|
| 2 | 85,253 | 0.2255 | 1.6480 | 2,516.6 | 0.1881 | 1.7262 | 2,000.7 |
| 3 | 68,997 | **0.2416** | 1.5296 | **2,555.6** | 0.2121 | 1.5880 | 1,975.7 |
| 4 (chosen) | 61,562 | 0.2317 | 1.5468 | 2,251.2 | 0.1906 | 1.7844 | 1,820.0 |
| 5 | 55,913 | 0.2281 | 1.5323 | 2,073.4 | 0.1882 | 1.5933 | 1,653.1 |
| 6 | 51,583 | 0.2179 | **1.4709** | 1,940.4 | 0.1554 | 1.6691 | 1,512.7 |
| 7 | 48,458 | 0.2148 | 1.4785 | 1,812.3 | 0.1453 | 1.6130 | 1,435.8 |
| 8 | 45,708 | 0.1895 | 1.5170 | 1,719.7 | 0.1578 | 1.5663 | 1,391.5 |
| 9 | 43,213 | 0.1914 | 1.5003 | 1,652.7 | 0.1397 | 1.5503 | 1,330.3 |
| 10 | 41,033 | 0.1973 | 1.4729 | 1,597.0 | 0.1357 | 1.6830 | 1,281.2 |

* Silhouette (higher = better) and Calinski–Harabasz (higher = better) are maximal at **K = 3**; Davies–Bouldin (lower = better) is lowest at K = 6 but only varies between 1.47 and 1.55 for K = 3…7. The elbow plot shows no sharp bend.
* K-Means is better than Ward on all three indices at every K.
* **All silhouette scores are below 0.25: the data do not contain strongly separated groups.** The segmentation is a practical partition of a continuum, and segment borders are soft.
* **Why K = 4 although K = 3 scores slightly higher:** the metric cost is small (silhouette 0.2317 vs 0.2416), K = 4 is equally reproducible (seed ARI ≥ 0.999; 80%-subsample ARI mean 0.984),
  and it mainly splits one mixed K = 3 group of 2,482 customers into two behaviourally different groups (1,303 regular instalment buyers and 1,139 low-activity customers). The price is lower cohesion in two clusters. K = 3 remains a defensible alternative (change `FINAL_K` in `src/analysis.py`).
* Robustness: agreement of the final solution with Ward (K = 4) is moderate (ARI 0.55); with all 17 numeric features instead of 13 it is 0.81; without the log transform the clusters are driven by extreme customers (ARI 0.26).

### Customer segments (K = 4)
Clusters are numbered by decreasing size. Means are in original units; the full table (means and medians for all 17 variables) is in [`outputs/cluster_profiles.csv`](outputs/cluster_profiles.csv).

| Cluster | Name | Customers | % | Purchases (mean) | Cash-advance amount (mean) | Balance (mean) | Payments (mean) | Credit limit (median) |
|---|---|---|---|---|---|---|---|---|
| 0 | Cash-advance users | 2,881 | 33.9% | 147 | 2,049 | 2,423 | 1,744 | 3,000 |
| 1 | High-volume purchasers | 2,397 | 28.2% | 2,652 | 810 | 2,153 | 2,916 | 6,000 |
| 2 | Regular instalment buyers | 2,010 | 23.6% | 660 | 109 | 542 | 829 | 2,000 |
| 3 | Low-activity customers | 1,212 | 14.3% | 322 | 174 | 66 | 783 | 2,750 |

| Cluster | Purchases freq. (mean) | Full-payment purch. freq. (mean) | Instalment freq. (mean) | Cash-adv. freq. (mean) | Balance-update freq. (mean) | Full payment % (mean) | Purchases per customer (median) |
|---|---|---|---|---|---|---|---|
| 0 | 0.09 | 0.05 | 0.04 | 0.28 | 0.95 | 0.03 | 0 |
| 1 | 0.84 | 0.57 | 0.55 | 0.11 | 0.98 | 0.18 | 25 |
| 2 | 0.77 | 0.05 | 0.72 | 0.02 | 0.94 | 0.27 | 12 |
| 3 | 0.27 | 0.09 | 0.18 | 0.03 | 0.40 | 0.19 | 3 |

| Cluster | Description (all statements are from the table above or `cluster_profiles.csv`) |
|---|---|
| **0 – Cash-advance users** (33.9%) | Use the card to withdraw cash rather than to buy: median 0 purchases (mean purchase frequency 0.09), median cash advance 1,243, highest cash-advance frequency (0.28), highest average balance (2,423), lowest share of full payments (0.03). Most cohesive cluster (silhouette 0.33). |
| **1 – High-volume purchasers** (28.2%) | Most intensive purchasers: median 25 purchases, mean purchases 2,652 (full-payment 1,779, instalments 873), highest credit limits (median 6,000) and highest payments (2,916). Some also take cash advances (mean frequency 0.11). |
| **2 – Regular instalment buyers** (23.6%) | Frequent, moderate purchases made mostly in instalments (mean instalment frequency 0.72; instalments 588 vs full-payment purchases 73), lowest credit limits (median 2,000), small balances, almost no cash advances, highest share of full payments (0.27). |
| **3 – Low-activity customers** (14.3%) | Little activity of any kind: balance updated rarely (mean frequency 0.40 vs ≥ 0.94 elsewhere), few purchases (mean 4.1), smallest balance (mean 66). 18.6% have a missing `min_payments`. Least cohesive cluster (silhouette 0.13); heterogeneous. |

No claim is made about profitability, creditworthiness or response to marketing: the data contain no revenue, fees, interest, default or campaign information.

## Marketing recommendations
Hypotheses to be tested with control groups, each tied to an observed characteristic (details, benefits and limitations: notebook Section 6).

| Segment | Observed | Recommendation |
|---|---|---|
| Cash-advance users | Almost no purchases, frequent cash advances, high balance | Purchase-activation offers (bonus points / cashback on first purchases, instalment option); communicate lower-cost alternatives to cash advances where the company offers them; trigger on cash-advance events. Must be fair and compliant with consumer-credit rules. |
| High-volume purchasers | Highest purchase volume, payments and credit limits | Retention and loyalty: tiered rewards, partner offers, premium-card / limit-review offers subject to the company's own credit assessment. |
| Regular instalment buyers | Frequent instalment purchases, lowest limits, highest full-payment share | Instalment-oriented merchant promotions (interest-free plans for larger purchases), instalment-product cross-sell, eligibility checks for limit increases. |
| Low-activity customers | Rare balance updates, few purchases, smallest balances | Low-cost reactivation (first-purchase incentive, app / e-mail prompts) plus a short survey to learn why the card is little used; pilot first because the segment is heterogeneous. |

## Limitations
* **Weak cluster structure** (silhouette ≤ 0.24 for all K); algorithms agree only moderately (K-Means vs Ward ARI 0.55). Use segments for broad targeting, not for decisions about individuals.
* **K is a judgement call**: K = 3 is better on silhouette and Calinski–Harabasz; K = 4 was chosen for interpretability at a small metric cost. Two of the four clusters (1 and 3) have soft borders (11.9% and 19.8% of their members are closer to another cluster).
* **Definitions in the brief vs. data:** `paid_advance` (described as a count, behaves like an amount) and `full_purchases` (described as a maximum, behaves like a total). Interpreted according to the data; needs confirmation.
* **Imputation:** 298 `min_payments` values were filled with the median; they are concentrated in Cluster 3.
* **Six months, no demographics, revenue, risk or campaign data**: no profitability or credit-risk statements are possible; recommendations are untested hypotheses.
* No external validation or ground truth; segments were fitted and profiled on the same data.

## Installation
```bash
git clone <your-repository-url> customer-segmentation
cd customer-segmentation
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Place the dataset at `data/customers.csv` (see [`data/README.md`](data/README.md)).

## How to run
```bash
# Option A – the notebook (recommended; includes all explanations and figures)
jupyter notebook notebooks/customer_segmentation.ipynb      # then Kernel → Restart & Run All

# Option B – command line, tables only (no figures): writes the three CSV files into outputs/
python -m src.analysis
python -m src.analysis --data path/to/other.csv --out some/folder
```
Runtime: about 1–2 minutes. All randomness is controlled by `SEED = 42` (K-Means with 20 restarts), so repeated runs give identical results on the same package versions.
The notebook checks at the end that its tables are identical to those of `python -m src.analysis`.
Different versions of scikit-learn may change K-Means results slightly; the notebook contains assertions that stop with a clear message if the cluster names no longer match the data.

Tested with Python 3.12.3, pandas 3.0.6, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2, seaborn 0.13.2.

## Repository structure
```
customer-segmentation/
├── README.md                    this file
├── DATA_DICTIONARY.md           variable definitions, observed data notes, output-file descriptions
├── PRESENTATION_NOTES.md        10-minute presentation plan, numbers, likely questions and answers
├── requirements.txt
├── .gitignore                   excludes data/ and customer-level outputs
├── data/
│   └── README.md                how to obtain the data (the data itself is not committed)
├── notebooks/
│   └── customer_segmentation.ipynb   full workflow with explanations, outputs and figures
├── src/
│   ├── __init__.py
│   └── analysis.py              reusable functions and all analysis settings; `python -m src.analysis`
└── outputs/
    ├── evaluation_metrics.csv   K-Means and Ward metrics for K = 2…10
    ├── cluster_profiles.csv     size, % and mean/median of all variables per segment
    ├── customer_segments.csv    customer id → segment (not committed: contains identifiers)
    └── figures/                 15 PNG figures produced by the notebook
```

## Data and privacy
No credentials or secrets are used. The dataset (customer-level financial behaviour) and the customer-to-segment table are excluded from version control until redistribution rights and privacy implications have been confirmed.
