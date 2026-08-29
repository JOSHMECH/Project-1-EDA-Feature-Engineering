"""
run_pipeline.py
-----------------
End-to-end driver for Project 1. Executes the full EDA + feature
engineering pipeline against the real raw dataset, saves the cleaned
dataset, generates all figures, and writes a JSON summary of real
metrics used to populate the notebook and report.
"""

import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd

from data_cleaning import (
    assess_data_quality, choose_imputation_strategy, remove_duplicate_rows,
    iqr_bounds, zscore_outlier_mask, winsorize_series
)
from feature_engineering import engineer_all_features
from visualization import (
    plot_numeric_distribution, plot_boxplot, plot_categorical_counts,
    plot_time_series, plot_correlation_heatmap, plot_grouped_bar
)

BASE = os.path.dirname(__file__)
RAW_PATH = os.path.join(BASE, "data", "raw", "ecommerce_orders_raw.csv")
PROCESSED_PATH = os.path.join(BASE, "data", "processed", "clean_dataset.csv")
FIG_DIR = os.path.join(BASE, "outputs", "figures")
TABLE_DIR = os.path.join(BASE, "outputs", "tables")
os.makedirs(TABLE_DIR, exist_ok=True)

summary = {}

# 1-3: Load & understand dataset
df = pd.read_csv(RAW_PATH)
df["Date"] = pd.to_datetime(df["Date"])
summary["shape_raw"] = list(df.shape)
summary["columns"] = list(df.columns)
summary["dtypes_raw"] = {c: str(t) for c, t in df.dtypes.items()}
summary["describe_numeric"] = df.describe(include=[np.number]).round(2).to_dict()

# 4: Data quality assessment
quality_report = assess_data_quality(df)
quality_report["shape"] = list(quality_report["shape"])
summary["quality_report_raw"] = quality_report

# 5: Missing-value analysis (per numeric column)
numeric_cols = ["Quantity", "UnitPrice", "ItemsInCart", "TotalPrice"]
imputation_decisions = {}
for col in numeric_cols:
    strat = choose_imputation_strategy(df[col])
    imputation_decisions[col] = {
        "missing_fraction": float(df[col].isna().mean()),
        "skew": float(df[col].dropna().skew()),
        "chosen_strategy": strat,
    }
summary["imputation_decisions"] = imputation_decisions

# 6: Duplicate handling
df_clean, n_removed_exact = remove_duplicate_rows(df)
df_clean, n_removed_orderid = remove_duplicate_rows(df_clean, subset=["OrderID"])
summary["duplicates_removed_exact_rows"] = n_removed_exact
summary["duplicates_removed_duplicate_orderids"] = n_removed_orderid
summary["shape_after_dedup"] = list(df_clean.shape)

# 7: Outlier detection (IQR + Z-score) on key numeric columns
outlier_report = {}
outlier_cols = ["UnitPrice", "Quantity", "TotalPrice", "ItemsInCart"]
for col in outlier_cols:
    lower, upper = iqr_bounds(df_clean[col])
    iqr_mask = (df_clean[col] < lower) | (df_clean[col] > upper)
    z_mask = zscore_outlier_mask(df_clean[col])
    outlier_report[col] = {
        "iqr_lower_bound": round(float(lower), 2),
        "iqr_upper_bound": round(float(upper), 2),
        "iqr_outlier_count": int(iqr_mask.sum()),
        "zscore_outlier_count": int(z_mask.sum()),
    }
summary["outlier_report"] = outlier_report

# Treatment decision: TotalPrice and UnitPrice are legitimate high-value
# transactions (bulk orders of expensive electronics), not data errors --
# winsorize (cap) rather than delete, to preserve row count and avoid
# discarding genuine revenue-driving orders. Quantity and ItemsInCart are
# bounded by business rules (1-10) so IQR/Z flags there are inspected but
# not treated as errors.
for col in ["UnitPrice", "TotalPrice"]:
    lower, upper = iqr_bounds(df_clean[col])
    df_clean[col] = winsorize_series(df_clean[col], lower, upper)
summary["winsorized_columns"] = ["UnitPrice", "TotalPrice"]

# Recompute TotalPrice consistency note (Quantity * UnitPrice may now
# differ slightly from TotalPrice for winsorized rows -- expected and
# documented, since TotalPrice was capped independently)

# 8: Feature engineering (>= 3 new features; we create 5)
df_features = engineer_all_features(df_clean)
new_features = ["AvgPricePerItem", "LargeOrderIndicator", "WeekendOrderIndicator",
                 "CouponUsedIndicator", "HighValueOrderIndicator"]
summary["engineered_features"] = new_features
summary["engineered_feature_stats"] = df_features[new_features].describe().round(3).to_dict()

# 9: EDA visualizations
plot_numeric_distribution(df_features, "TotalPrice", FIG_DIR)
plot_numeric_distribution(df_features, "UnitPrice", FIG_DIR)
plot_boxplot(df_features, "TotalPrice", FIG_DIR)
plot_boxplot(df_features, "UnitPrice", FIG_DIR)
plot_categorical_counts(df_features, "Product", FIG_DIR)
plot_categorical_counts(df_features, "PaymentMethod", FIG_DIR)
plot_categorical_counts(df_features, "OrderStatus", FIG_DIR)
plot_time_series(df_features, "Date", "TotalPrice", FIG_DIR, freq="W")
plot_grouped_bar(df_features, "Product", "TotalPrice", FIG_DIR, agg="mean")
plot_grouped_bar(df_features, "ReferralSource", "TotalPrice", FIG_DIR, agg="sum")
numeric_for_corr = ["Quantity", "UnitPrice", "ItemsInCart", "TotalPrice",
                     "AvgPricePerItem", "LargeOrderIndicator",
                     "WeekendOrderIndicator", "CouponUsedIndicator",
                     "HighValueOrderIndicator"]
plot_correlation_heatmap(df_features, numeric_for_corr, FIG_DIR)

# 10: Final data-quality check
final_quality = assess_data_quality(df_features)
final_quality["shape"] = list(final_quality["shape"])
summary["final_quality_report"] = final_quality

# 11: Save cleaned dataset
df_features.to_csv(PROCESSED_PATH, index=False)
summary["processed_path"] = PROCESSED_PATH
summary["shape_final"] = list(df_features.shape)

# 12: Final insights (computed, not invented)
insights = {}
insights["top_product_by_revenue"] = (
    df_features.groupby("Product")["TotalPrice"].sum().idxmax()
)
insights["top_referral_source_by_revenue"] = (
    df_features.groupby("ReferralSource")["TotalPrice"].sum().idxmax()
)
insights["weekend_vs_weekday_avg_order_value"] = {
    "weekend": round(float(df_features.loc[df_features.WeekendOrderIndicator == 1, "TotalPrice"].mean()), 2),
    "weekday": round(float(df_features.loc[df_features.WeekendOrderIndicator == 0, "TotalPrice"].mean()), 2),
}
insights["coupon_vs_no_coupon_avg_order_value"] = {
    "coupon_used": round(float(df_features.loc[df_features.CouponUsedIndicator == 1, "TotalPrice"].mean()), 2),
    "no_coupon": round(float(df_features.loc[df_features.CouponUsedIndicator == 0, "TotalPrice"].mean()), 2),
}
insights["cancellation_rate_pct"] = round(
    float((df_features["OrderStatus"] == "Cancelled").mean() * 100), 2
)
insights["return_rate_pct"] = round(
    float((df_features["OrderStatus"] == "Returned").mean() * 100), 2
)
summary["final_insights"] = insights

with open(os.path.join(TABLE_DIR, "pipeline_summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=str)

print(json.dumps(summary, indent=2, default=str))
