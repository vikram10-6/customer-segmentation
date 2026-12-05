# Presentation notes – Customer Segmentation for Marketing Optimization

Target length: **10 minutes** (+ questions). Focus on insights, not code, as requested in the brief. All numbers below come from the executed analysis (`outputs/` and the notebook).

## 1. Timing and structure

| Time | Slide | Content | Figure |
|---|---|---|---|
| 0:00–0:45 | 1. Problem and objective | Credit-card company wants targeted marketing; 8,500 customers, 6 months of behaviour; find segments, describe them, recommend actions. Exploratory – no single right answer, so I justify each step. | – |
| 0:45–2:45 | 2. Key exploratory findings | See 2.1 below | `06_spending_behaviour.png`, `08_cash_advance_behaviour.png`, `05_correlation_matrix.png` |
| 2:45–4:15 | 3. Preprocessing | ID removed; median imputation; outliers kept but log-transformed; 13 features; z-score | `04_log_transform_effect.png` |
| 4:15–6:00 | 4. Clustering and choice of K | K-Means vs Ward; four metrics; K = 3 vs K = 4 | `09_model_selection_metrics.png`, K=3→K=4 cross-table |
| 6:00–8:00 | 5. The four segments | Names, sizes, defining behaviour | `11_cluster_sizes.png`, `12_cluster_heatmap_zscores.png`, `13_cluster_amounts.png` |
| 8:00–9:15 | 6. Marketing recommendations | One action per segment, tied to evidence | table (Section 4 below) |
| 9:15–10:00 | 7. Limitations and next steps | Weak structure, K judgement, definitions, no response data | – |

## 2. What to say

### 2.1 Key exploratory findings (≈ 2 min)
* Data are clean: 8,500 rows, no duplicates; only `credit_limit` (1 missing) and `min_payments` (298 missing, 227 of them customers with zero payments).
* Amount variables are extremely right-skewed (skewness up to 13.8); the top 10% of customers make 53.6% of purchase amount and 59.3% of cash-advance amount.
* **22.8% of customers made no purchase at all**; 48.2% use cash advances: 51.8% purchases only, 22.8% cash advances only, 25.4% both.
* Strong redundancy: `purchases_amount` ≈ `full_purchases` + `installments` (r = 0.92 with full purchases), purchase frequency vs instalment frequency r = 0.86, cash-advance frequency vs number of cash advances r = 0.80.
* Repaying in full is rare: `full_payment_prc` = 0 for 66.2% of customers.

### 2.2 Preprocessing (≈ 1.5 min)
* Why each step: ID is a label; median imputation robust and avoids deleting a behaviour group; outliers are real big spenders → keep, log(1 + x) on 8 skewed variables; 13 features after removing 4 redundant/near-constant ones; z-score because K-Means uses Euclidean distance.
* Evidence that it matters: without the log the clusters are driven by extremes (ARI 0.26 vs final); with all 17 features the result is similar (ARI 0.81).

### 2.3 Clustering and K (≈ 1.75 min)
* K-Means (20 restarts, seed 42), K = 2…10; Ward as comparison.
* Silhouette and CH peak at K = 3 (0.2416; 2,555.6); K = 4: 0.2317; 2,251.2; DB lowest at K = 6 (1.4709) but nearly flat; elbow gradual.
* **Honest message:** every silhouette < 0.25 → continuum, soft borders.
* I choose **K = 4**: small metric cost, same stability, and it splits the mixed third K = 3 group (2,482 → 1,303 + 1,139) into instalment buyers vs low-activity customers. K = 3 is the statistical alternative.

### 2.4 Segments (≈ 2 min)
| # | Name | Customers | Defining evidence |
|---|---|---|---|
| 0 | Cash-advance users | 2,881 (33.9%) | Median 0 purchases; median cash advance 1,243; cash-advance frequency 0.28; mean balance 2,423; full-payment share 0.03 |
| 1 | High-volume purchasers | 2,397 (28.2%) | Median 25 purchases; mean purchases 2,652; credit limit (median) 6,000; payments 2,916 |
| 2 | Regular instalment buyers | 2,010 (23.6%) | Purchase frequency 0.77, instalment frequency 0.72; instalments 588 vs full-payment 73; credit limit (median) 2,000; full-payment share 0.27 |
| 3 | Low-activity customers | 1,212 (14.3%) | Balance-update frequency 0.40; purchases 4.1 on average; mean balance 66; silhouette 0.13 (least cohesive) |

Say explicitly: *no claims about profitability or credit risk*; the data contain no revenue or default information.

### 2.5 Recommendations (≈ 1.25 min)
* **Cash-advance users:** purchase-activation offers and communication of lower-cost alternatives to cash advances (fair, compliant).
* **High-volume purchasers:** retention / loyalty rewards; premium or limit-review offers subject to the company's credit assessment.
* **Regular instalment buyers:** merchant instalment promotions; instalment-product cross-sell; eligibility checks for limit increases.
* **Low-activity customers:** low-cost reactivation pilot plus survey.
* All are hypotheses → A/B test with control groups.

### 2.6 Limitations and improvements (≈ 0.75 min)
Weak structure (silhouette ≤ 0.24); K is a judgement; two brief definitions do not match the data; median-imputed `min_payments` concentrated in Cluster 3; six months only; no outcome data. Next: GMM / HDBSCAN, time features, validation on later data, controlled campaign test.

## 3. Graphs to show (all in `outputs/figures/`)
1. `06_spending_behaviour.png` – 22.8% non-buyers and concentration of spending.
2. `08_cash_advance_behaviour.png` – cash-advance usage and its relation to purchasing.
3. `04_log_transform_effect.png` – why the log transform.
4. `09_model_selection_metrics.png` – elbow, silhouette, Davies–Bouldin, Calinski–Harabasz (K-Means and Ward).
5. `12_cluster_heatmap_zscores.png` – the segment signatures at a glance.
6. `13_cluster_amounts.png` and `14_cluster_frequencies.png` – detail for spending, repayment and frequencies.
7. Optional backup: `15_pca_projection.png` (shows overlap), `05_correlation_matrix.png`, `10_dendrogram_ward.png`.

## 4. Model results to quote

| K | Silhouette | Davies–Bouldin | Calinski–Harabasz | Smallest cluster % | Min. seed ARI |
|---|---|---|---|---|---|
| 3 | 0.2416 | 1.5296 | 2,555.6 | 29.2 | 0.997 |
| 4 | 0.2317 | 1.5468 | 2,251.2 | 14.3 | 0.999 |
| 5 | 0.2281 | 1.5323 | 2,073.4 | 13.5 | 0.999 |
| 6 | 0.2179 | 1.4709 | 1,940.4 | 11.3 | 0.990 |

Per-cluster silhouette (K = 4): cluster 0: 0.334, cluster 1: 0.156, cluster 2: 0.235, cluster 3: 0.132.
K = 3 → K = 4 cross-table (rows K = 3, columns K = 4):

| K=3 \ K=4 | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| 0 | 2,825 | 2 | 116 | 72 |
| 1 | 39 | 2,372 | 591 | 1 |
| 2 | 17 | 23 | 1,303 | 1,139 |

## 5. Likely questions and answers

**Q: Why K-Means?**

A: It is simple, scalable and its objective (within-cluster variance) is easy to explain and to evaluate with the standard indices. After log-transform and scaling the features are roughly symmetric and comparable, which suits K-Means' assumptions (Euclidean distance, compact similar-sized clusters). I cross-checked with Ward hierarchical clustering; K-Means scored better on all three indices at every K (e.g. K = 4: silhouette 0.232 vs 0.191).

**Q: Why K = 4 when K = 3 has better silhouette and Calinski–Harabasz?**

A: Correct, K = 3 is better on those two indices (silhouette 0.2416 vs 0.2317; CH 2,556 vs 2,251). The difference is small, both solutions are equally stable, and K = 4 splits one mixed group of 2,482 customers into regular instalment buyers (1,303) and low-activity customers (1,139) that call for different marketing. I am explicit that this is a judgement: the cost is lower cohesion in clusters 1 and 3. If one insists on a purely statistical choice, K = 3 is the answer, and the code switches with one parameter.

**Q: A silhouette of 0.23 is low. Is the clustering meaningful?**

A: It tells us the groups are not well separated: customers form a continuum. By the usual rule of thumb (Kaufman & Rousseeuw) values below about 0.25 indicate no substantial structure. I therefore present the segments as a pragmatic partition for marketing, not as natural categories, and I support them with stability checks (seed ARI ≥ 1.00, subsample ARI 0.98) and with the interpretability of the profiles. Stability shows the algorithm is reproducible, not that the groups are 'real'.

**Q: Explain the silhouette, Davies–Bouldin and Calinski–Harabasz indices.**

A: Silhouette: for each point, (b − a)/max(a, b) with a = mean distance to its own cluster and b = mean distance to the nearest other cluster; average over points; range −1 to 1, higher is better. Davies–Bouldin: average over clusters of the largest ratio (spread of two clusters)/(distance between their centres); lower is better. Calinski–Harabasz: (between-cluster dispersion/(K − 1)) / (within-cluster dispersion/(n − K)); higher is better, and it tends to favour small K.

**Q: What does the elbow method tell us here?**

A: Inertia always decreases with K; the elbow is where the decrease flattens. Here the decreases are 19.1% (2→3), 10.8% (3→4), 9.2% (4→5): a gradual curve without a sharp elbow, with the largest flattening at K = 3. So the elbow alone cannot decide; that is why I used several criteria plus stability and interpretability.

**Q: Why the log transform, and why log(1 + x)?**

A: Amount and count variables have skewness of up to 13.8; squared Euclidean distance would be dominated by a few very large customers. The log makes differences relative (100→200 counts like 1,000→2,000) and brings skewness mostly within ±0.3. Zeros are common (22.8% have no purchases) and log(0) is undefined, hence log(1 + x). Without it the clustering isolates extreme customers (sizes 3840, 3085, 1221, 354; ARI 0.26 against the final solution).

**Q: Why did you not remove the outliers?**

A: By the 1.5·IQR rule 7.8–11.6% of customers are outliers on each main amount variable, far too many to be errors; they are the big spenders. The top 10% of customers account for 53.6% of purchase amount, so removing them would delete the most important customers. I reduced their leverage with the log transform instead.

**Q: Why median imputation for `min_payments`? Does it bias the result?**

A: Only 298 values (3.5%) are missing, and 227 of those belong to customers with zero payments, so the gaps are probably structural. Deleting rows would remove that group; imputing 0 would be inconsistent (the smallest observed value is above 0); the median is robust to the heavy tail. It does bias those customers toward a 'typical' minimum payment, and they are concentrated in Cluster 3 (18.6% of that cluster vs ≤ 1.1% elsewhere), so I flag this when interpreting that cluster (it differs from the others on balance frequency, purchases and balances as well).

**Q: Why standardise?**

A: K-Means and Ward use Euclidean distance. Without scaling, `credit_limit` (thousands) would dominate `purchases_frequency` (0–1) purely because of units. After z-scoring every feature has mean 0 and standard deviation 1.

**Q: Which features did you drop and what if you had kept them?**

A: I dropped `customer_id` (an identifier), `purchases_amount` (equals full-payment + instalment purchases in 99.8% of rows), `purchases_installments_frequency` (r = 0.86 with purchases frequency), `nr_cash_advances` (r = 0.80 with cash-advance frequency) and `fixed_rate_period` (84.6% equal to 12). Reason: correlated variables are counted twice in a Euclidean distance. Check: with all 17 numeric features the K = 4 solution agrees with mine at ARI 0.81, so the story is not an artefact of the selection.

**Q: How stable are the clusters?**

A: For K = 4: re-fitting with 8 other seeds gives ARI ≥ 0.999; re-fitting on random 80% subsamples gives mean ARI 0.984 (min 0.971). However, Ward and K-Means agree only at ARI 0.55, so *boundary* customers are algorithm-dependent.

**Q: Why `n_init = 20` and a fixed seed?**

A: K-Means depends on the random initial centres and can end in a local optimum. Twenty restarts and keeping the lowest inertia makes the result reliable; the fixed seed (42) makes it exactly reproducible.

**Q: What are the assumptions and weaknesses of K-Means?**

A: Euclidean distance, roughly spherical clusters of similar size and variance, sensitivity to scale and outliers, K fixed in advance, hard assignments. I addressed scale and outliers through log + standardisation; alternatives for soft or non-spherical structure are Gaussian mixture models or density-based methods.

**Q: Why is the PCA plot not used for clustering?**

A: PCA is only for visualisation. The first two components explain 31% and 26% of the variance (57% together), so the 2-D picture loses a lot and the clusters overlap there; clustering was done in all 13 dimensions.

**Q: Why no train/test split?**

A: The task is unsupervised and descriptive: there is no label to predict and no generalisation error to measure. The imputation uses only column medians. A more complete validation would assign new customers (or a later period) to the existing segments and check that the profiles persist.

**Q: Are these segments profitable or risky customers?**

A: Nothing in the data allows this: there is no revenue, interest, fee, default or delinquency information. A low `full_payment_prc` or a high cash-advance use is not evidence of credit risk. The segments describe behaviour only.

**Q: The brief defines `paid_advance` as a number of transactions. Why did you treat it as an amount?**

A: In the data it reaches 47,137 while `nr_cash_advances` (the count) never exceeds 123, and it is positive in exactly the same rows as `nr_cash_advances`. So it behaves like a cash-advance amount. Likewise `full_purchases` (a 'maximum' in the brief) satisfies `purchases_amount ≈ full_purchases + installments` and behaves like a total. I flagged both and would confirm them with the lecturer. The cash-advance segment is confirmed by `nr_cash_advances` and `cash_advance_frequency` as well, so the main conclusion does not depend on this.

**Q: How would you validate the marketing recommendations?**

A: With randomised controlled campaigns per segment (treatment vs. control), measuring uplift in the target behaviour (purchase activity, retention) as well as costs. The segmentation itself has never been tested against response data.

**Q: What would you do with more time or data?**

A: Gaussian mixture or HDBSCAN for soft/irregular structure; time-series features (trend within the six months); demographic and product data; revenue/cost data to prioritise segments; temporal validation of segment persistence.


## 6. Checklist before presenting
* Re-run the notebook (Restart & Run All) and make sure the figures in `outputs/figures/` are refreshed.
* Know the three index formulas, the K = 3 vs K = 4 argument and the two data-definition mismatches.
* Do not claim profitability, credit risk or campaign response.
