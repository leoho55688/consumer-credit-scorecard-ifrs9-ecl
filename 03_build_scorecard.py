import pickle
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sqlalchemy import create_engine

from config import engine

print("Loading model_cohort from MySQL...")
df = pd.read_sql("SELECT * FROM model_cohort", engine)

# 1. Select Application-Time Features Only (Avoid post-origination leakage)
num_features = [
    "loan_amnt",
    "term_months",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "loan_seq",
    "prev_delinq_2yrs",
    "prev_loan_amnt",
    "derogatory_flag",
]
cat_features = ["home_ownership", "purpose"]
target = "default_flag"

# Train / Test Split (70% Train, 30% Out-of-Sample Validation)
train_df, test_df = train_test_split(
    df[num_features + cat_features + [target]],
    test_size=0.30,
    random_state=42,
    stratify=df[target],
)


# 2. WoE & IV Calculation Engine
def compute_woe_iv(train_series, y_train, is_numeric=True, max_bins=5):
    temp = pd.DataFrame({"x": train_series, "y": y_train})

    if is_numeric:
        # Handle low-cardinality numerics (like term_months or flags) vs continuous
        if temp["x"].nunique() <= max_bins:
            temp["bin"] = temp["x"].fillna(-999).astype(str)
            bin_edges = None
        else:
            _, bin_edges = pd.qcut(
                temp["x"], q=max_bins, retbins=True, duplicates="drop"
            )
            bin_edges[0] = -np.inf
            bin_edges[-1] = np.inf
            temp["bin"] = (
                pd.cut(temp["x"], bins=bin_edges, include_lowest=True)
                .astype(str)
                .fillna("Missing")
            )
    else:
        temp["bin"] = temp["x"].fillna("Missing").astype(str)
        bin_edges = None

    # Aggregate Goods (y=0) and Bads (y=1) per bin
    stats = (
        temp.groupby("bin", observed=False)["y"]
        .agg(total="count", bad="sum")
        .reset_index()
    )
    stats["good"] = stats["total"] - stats["bad"]

    # Smoothing (+0.5) prevents division by zero on rare bins
    total_good = stats["good"].sum()
    total_bad = stats["bad"].sum()
    stats["dist_good"] = (stats["good"] + 0.5) / total_good
    stats["dist_bad"] = (stats["bad"] + 0.5) / total_bad

    # WoE = ln(% Good / % Bad) -> Higher WoE = Lower Risk
    stats["woe"] = np.log(stats["dist_good"] / stats["dist_bad"])
    stats["iv_bin"] = (stats["dist_good"] - stats["dist_bad"]) * stats["woe"]
    iv = stats["iv_bin"].sum()

    woe_map = dict(zip(stats["bin"], stats["woe"]))
    return woe_map, iv, bin_edges


def apply_woe(series, woe_map, bin_edges=None, is_numeric=True):
    if is_numeric:
        if bin_edges is not None:
            binned = (
                pd.cut(series, bins=bin_edges, include_lowest=True)
                .astype(str)
                .fillna("Missing")
            )
        else:
            binned = series.fillna(-999).astype(str)
    else:
        binned = series.fillna("Missing").astype(str)
    return binned.map(woe_map).fillna(0.0)


print("\nCalculating Weight of Evidence (WoE) and Information Value (IV)...")
iv_records = []
woe_transformers = {}

for col in num_features:
    woe_map, iv, edges = compute_woe_iv(
        train_df[col], train_df[target], is_numeric=True
    )
    iv_records.append({"Feature": col, "Type": "Numeric", "IV": round(iv, 4)})
    woe_transformers[col] = {
        "woe_map": woe_map,
        "bin_edges": edges,
        "is_numeric": True,
    }

for col in cat_features:
    woe_map, iv, edges = compute_woe_iv(
        train_df[col], train_df[target], is_numeric=False
    )
    iv_records.append(
        {"Feature": col, "Type": "Categorical", "IV": round(iv, 4)}
    )
    woe_transformers[col] = {
        "woe_map": woe_map,
        "bin_edges": None,
        "is_numeric": False,
    }

iv_summary = pd.DataFrame(iv_records).sort_values(by="IV", ascending=False)
print("\n--- Information Value (IV) Feature Selection ---")
print(iv_summary.to_string(index=False))

# Keep features with IV >= 0.02 (Standard Credit Risk Threshold)
selected_features = iv_summary[iv_summary["IV"] >= 0.02]["Feature"].tolist()
print(
    f"\nSelected {len(selected_features)} predictive features (IV >= 0.02): {selected_features}"
)

# Transform Train and Test into WoE matrices
X_train_woe = pd.DataFrame(index=train_df.index)
X_test_woe = pd.DataFrame(index=test_df.index)

for col in selected_features:
    meta = woe_transformers[col]
    X_train_woe[col] = apply_woe(
        train_df[col], meta["woe_map"], meta["bin_edges"], meta["is_numeric"]
    )
    X_test_woe[col] = apply_woe(
        test_df[col], meta["woe_map"], meta["bin_edges"], meta["is_numeric"]
    )

y_train = train_df[target].values
y_test = test_df[target].values

# 3. Train Logistic Regression Scorecard
clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
clf.fit(X_train_woe, y_train)

# Predict Probability of Default (PD)
train_pd = clf.predict_proba(X_train_woe)[:, 1]
test_pd = clf.predict_proba(X_test_woe)[:, 1]

# 4. Evaluate HK Retail Risk Metrics: ROC-AUC, Gini, and KS Statistic
auc_train = roc_auc_score(y_train, train_pd)
auc_test = roc_auc_score(y_test, test_pd)
gini_test = 2 * auc_test - 1

# KS Statistic: max separation between Good (y=0) and Bad (y=1) cumulative distributions
ks_stat, _ = ks_2samp(test_pd[y_test == 1], test_pd[y_test == 0])

print("\n--- Scorecard Validation Metrics (Out-of-Sample Test Set) ---")
print(f"Train ROC-AUC : {auc_train:.4f}")
print(f"Test ROC-AUC  : {auc_test:.4f}")
print(f"Test Gini     : {gini_test:.4f}")
print(f"Test KS Stat  : {ks_stat:.4f} ({ks_stat*100:.2f}%)")

# 5. PDO Score Scaling (PDO = 20, Base Score = 600 at 50:1 Good:Bad Odds)
PDO = 20
BASE_SCORE = 600
BASE_ODDS = 50.0  # 50 Good to 1 Bad

factor = PDO / np.log(2)
offset = BASE_SCORE - factor * np.log(BASE_ODDS)


def pd_to_score(pd_array):
    # Clip PD to avoid log(0)
    pd_clipped = np.clip(pd_array, 1e-6, 1 - 1e-6)
    # Good:Bad odds = (1 - PD) / PD
    log_odds_good = np.log((1.0 - pd_clipped) / pd_clipped)
    scores = offset + factor * log_odds_good
    return np.clip(np.round(scores), 300, 850).astype(int)


test_scores = pd_to_score(test_pd)
test_eval = pd.DataFrame(
    {"default_flag": y_test, "pd": test_pd, "score": test_scores}
)

print("\n--- Score Distribution Summary (Test Set) ---")
print(f"Min Score : {test_eval['score'].min()}")
print(f"Mean Score: {test_eval['score'].mean():.1f}")
print(f"Max Score : {test_eval['score'].max()}")
print(
    f"Avg Score (Non-Defaults): {test_eval[test_eval['default_flag']==0]['score'].mean():.1f}"
)
print(
    f"Avg Score (Defaults)    : {test_eval[test_eval['default_flag']==1]['score'].mean():.1f}"
)

# 6. Save Scorecard Artifacts for Step 3 (IFRS 9 ECL Simulation)
artifacts = {
    "selected_features": selected_features,
    "woe_transformers": woe_transformers,
    "model": clf,
    "pdo_params": {
        "PDO": PDO,
        "BASE_SCORE": BASE_SCORE,
        "BASE_ODDS": BASE_ODDS,
        "factor": factor,
        "offset": offset,
    },
    "metrics": {
        "test_auc": auc_test,
        "test_gini": gini_test,
        "test_ks": ks_stat,
    },
}

with open("scorecard_artifacts.pkl", "wb") as f:
    pickle.dump(artifacts, f)

print("\nSaved trained scorecard artifacts to 'scorecard_artifacts.pkl'.")
