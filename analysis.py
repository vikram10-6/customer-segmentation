"""
Reusable analysis code for the credit-card customer segmentation project.

The notebook (notebooks/customer_segmentation.ipynb) imports these functions so that
every step is visible and explained there, while the logic lives in one place.

Run the whole numerical pipeline without Jupyter (tables only, no figures):
    python -m src.analysis                      # uses data/customers.csv
    python -m src.analysis --data path/to.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------- #
# Configuration (every analytical decision that is a "setting" lives here)
# --------------------------------------------------------------------------- #
SEED = 42                      # global random seed (KMeans, subsampling)
N_INIT = 20                    # KMeans restarts; the run with the lowest inertia is kept
K_RANGE = range(2, 11)         # candidate numbers of clusters
FINAL_K = 4                    # chosen number of clusters (justified in the notebook)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "customers.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"

ID_COL = "customer_id"

# Columns that are non-negative and strongly right-skewed -> log(1 + x)
LOG_FEATURES = [
    "balance_account", "full_purchases", "installments", "paid_advance",
    "nr_purchases", "credit_limit", "payments", "min_payments",
]

# Features used for clustering (13). Frequencies / percentages are already bounded in [0, 1].
CLUSTER_FEATURES = [
    "balance_account", "balance_frequency_update",
    "full_purchases", "installments", "purchases_frequency", "full_purchases_frequency",
    "nr_purchases",
    "paid_advance", "cash_advance_frequency",
    "credit_limit", "payments", "min_payments", "full_payment_prc",
]

# Features kept OUT of the clustering input, with the reason (displayed in the notebook).
EXCLUDED_FEATURES = {
    "customer_id": "Identifier, carries no behavioural information.",
    "purchases_amount": "Equals full_purchases + installments in 99.8% of rows (r = 0.92 with full_purchases); "
                        "keeping the two components preserves the split by purchase type without double counting.",
    "purchases_installments_frequency": "Correlated r = 0.86 with purchases_frequency; instalment behaviour is still "
                                        "represented by the 'installments' amount.",
    "nr_cash_advances": "Correlated r = 0.80 with cash_advance_frequency (and 0.66 with paid_advance); "
                        "cash-advance behaviour is already represented by two features.",
    "fixed_rate_period": "Almost constant (12 months for 84.6% of customers) and weakly correlated with all "
                         "other features, so it adds little structure.",
}

# Business names, keyed by cluster id (clusters are numbered by decreasing size).
# Filled in after inspecting the profiles; the notebook asserts that each name still
# matches the data, so a changed clustering cannot silently receive wrong names.
CLUSTER_NAMES: dict = {
    0: "Cash-advance users",
    1: "High-volume purchasers",
    2: "Regular instalment buyers",
    3: "Low-activity customers",
}


# --------------------------------------------------------------------------- #
# Loading and data quality
# --------------------------------------------------------------------------- #
def load_data(path: Path | str = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def numeric_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c != ID_COL]


def consistency_checks(df: pd.DataFrame) -> pd.Series:
    """Counts of rows that contradict, or reveal, how the feature definitions in the brief behave."""
    checks = {
        "full_purchases > purchases_amount": int((df.full_purchases > df.purchases_amount + 1e-6).sum()),
        "cash_advance_frequency > 1": int((df.cash_advance_frequency > 1).sum()),
        "balance_account > credit_limit": int((df.balance_account > df.credit_limit).sum()),
        "purchases_amount > 0 but nr_purchases == 0": int(((df.purchases_amount > 0) & (df.nr_purchases == 0)).sum()),
        "purchases_amount == 0 but nr_purchases > 0": int(((df.purchases_amount == 0) & (df.nr_purchases > 0)).sum()),
        "purchases_amount != full_purchases + installments (|diff| > 0.01)":
            int((np.abs(df.purchases_amount - df.full_purchases - df.installments) > 0.01).sum()),
        "paid_advance > 0 differs from nr_cash_advances > 0": int(((df.paid_advance > 0) != (df.nr_cash_advances > 0)).sum()),
    }
    return pd.Series(checks, name="n_rows")


def iqr_outlier_table(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Tukey rule: a value is flagged if it lies more than 1.5 * IQR beyond Q1 / Q3."""
    rows = []
    for c in cols:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((df[c] < lo) | (df[c] > hi)).sum())
        rows.append({"feature": c, "skewness": df[c].skew(), "n_outliers_iqr": n_out,
                     "pct_outliers": 100 * n_out / df[c].notna().sum(),
                     "median": df[c].median(), "max": df[c].max()})
    return pd.DataFrame(rows).set_index("feature")


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def impute_median(df: pd.DataFrame, cols=("credit_limit", "min_payments")) -> pd.DataFrame:
    """Median imputation (robust to the heavy right tails of both variables)."""
    out = df.copy()
    for c in cols:
        out[c] = out[c].fillna(out[c].median())
    return out


def build_feature_matrix(df_imputed: pd.DataFrame, features=CLUSTER_FEATURES, log_features=LOG_FEATURES):
    """log1p on skewed columns, then StandardScaler. Returns (X_log DataFrame, Z ndarray, scaler)."""
    X = df_imputed[list(features)].copy()
    to_log = [c for c in log_features if c in X.columns]
    X[to_log] = np.log1p(X[to_log])
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)
    return X, Z, scaler


# --------------------------------------------------------------------------- #
# Clustering and evaluation
# --------------------------------------------------------------------------- #
def scores(Z: np.ndarray, labels: np.ndarray) -> dict:
    return {
        "silhouette": silhouette_score(Z, labels),
        "davies_bouldin": davies_bouldin_score(Z, labels),
        "calinski_harabasz": calinski_harabasz_score(Z, labels),
    }


def evaluate_kmeans(Z: np.ndarray, k_range=K_RANGE, seed: int = SEED, n_init: int = N_INIT) -> pd.DataFrame:
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(Z)
        rows.append({"method": "kmeans", "k": k, "inertia": km.inertia_, **scores(Z, km.labels_)})
    return pd.DataFrame(rows)


def ward_linkage(Z: np.ndarray):
    return linkage(Z, method="ward")


def evaluate_ward(Z: np.ndarray, link, k_range=K_RANGE) -> pd.DataFrame:
    rows = []
    for k in k_range:
        labels = fcluster(link, k, criterion="maxclust")
        rows.append({"method": "ward", "k": k, "inertia": np.nan, **scores(Z, labels)})
    return pd.DataFrame(rows)


def fit_final_kmeans(Z: np.ndarray, k: int = FINAL_K, seed: int = SEED, n_init: int = N_INIT):
    """Fit K-Means and renumber clusters by decreasing size (0 = largest) so ids are stable."""
    km = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(Z)
    order = pd.Series(km.labels_).value_counts().index.to_numpy()          # largest first
    remap = {old: new for new, old in enumerate(order)}
    labels = np.array([remap[l] for l in km.labels_])
    return km, labels


def seed_stability(Z, ref_labels, k, seeds, n_init=N_INIT) -> np.ndarray:
    """ARI between the reference solution and re-fits with other random seeds."""
    return np.array([adjusted_rand_score(ref_labels, KMeans(k, n_init=n_init, random_state=s).fit_predict(Z))
                     for s in seeds])


def subsample_stability(Z, ref_labels, k, n_rep=15, frac=0.8, seed=SEED, n_init=10) -> np.ndarray:
    """ARI between the reference labels and K-Means fitted on random 80% subsamples (compared on those rows)."""
    rng = np.random.RandomState(seed)
    out = []
    for i in range(n_rep):
        idx = rng.choice(len(Z), int(frac * len(Z)), replace=False)
        lab = KMeans(k, n_init=n_init, random_state=i).fit_predict(Z[idx])
        out.append(adjusted_rand_score(ref_labels[idx], lab))
    return np.array(out)


def per_cluster_silhouette(Z, labels) -> pd.DataFrame:
    s = silhouette_samples(Z, labels)
    d = pd.DataFrame({"cluster": labels, "s": s})
    out = d.groupby("cluster")["s"].agg(mean_silhouette="mean", share_negative=lambda x: (x < 0).mean())
    return out.round(3)


# --------------------------------------------------------------------------- #
# Profiling
# --------------------------------------------------------------------------- #
def profile_clusters(df_raw: pd.DataFrame, labels: np.ndarray, names: dict | None = None) -> pd.DataFrame:
    """One row per cluster: size, %, then mean_ and median_ of every numeric feature (raw units, NaNs skipped)."""
    names = names or {}
    d = df_raw.copy()
    d["cluster"] = labels
    cols = numeric_columns(df_raw)
    g = d.groupby("cluster")
    prof = pd.DataFrame({"size": g.size()})
    prof.insert(0, "cluster_name", [names.get(i, f"Cluster {i}") for i in prof.index])
    prof["pct_of_customers"] = 100 * prof["size"] / len(d)
    for c in cols:
        prof[f"mean_{c}"] = g[c].mean()
    for c in cols:
        prof[f"median_{c}"] = g[c].median()
    return prof


def run_pipeline(data_path: Path | str = DATA_PATH, out_dir: Path | str = OUT_DIR) -> dict:
    """Full numerical pipeline; writes the three CSV outputs. Used by `python -m src.analysis`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_data(data_path)
    Z = build_feature_matrix(impute_median(df))[1]
    metrics = pd.concat([evaluate_kmeans(Z), evaluate_ward(Z, ward_linkage(Z))], ignore_index=True)
    metrics.to_csv(out_dir / "evaluation_metrics.csv", index=False)
    _, labels = fit_final_kmeans(Z)
    prof = profile_clusters(df, labels, CLUSTER_NAMES)
    prof.to_csv(out_dir / "cluster_profiles.csv")
    seg = pd.DataFrame({ID_COL: df[ID_COL], "cluster": labels,
                        "cluster_name": [CLUSTER_NAMES.get(l, f"Cluster {l}") for l in labels]})
    seg.to_csv(out_dir / "customer_segments.csv", index=False)
    return {"metrics": metrics, "profiles": prof, "segments": seg}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(DATA_PATH))
    ap.add_argument("--out", default=str(OUT_DIR))
    a = ap.parse_args()
    res = run_pipeline(a.data, a.out)
    print(res["metrics"].round(4).to_string(index=False))
    print(res["profiles"][["cluster_name", "size", "pct_of_customers"]].round(2))
