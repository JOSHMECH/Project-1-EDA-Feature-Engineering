"""
data_cleaning.py
-----------------
Reusable functions for data-quality assessment, missing-value imputation,
duplicate handling, and outlier detection/treatment for Project 1.

These functions are written generically so they will correctly handle
missing values IF a dataset contains them -- even though the specific
e-commerce dataset used in this project turns out to have none.
"""

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer


def assess_data_quality(df: pd.DataFrame) -> dict:
    """
    Run a structured data-quality assessment on a DataFrame.

    Returns a dictionary summarizing:
      - missing value counts per column
      - number of exact duplicate rows
      - number of duplicate OrderIDs (business-key duplicates)
      - dtypes per column
    """
    report = {
        "shape": df.shape,
        "missing_per_column": df.isna().sum().to_dict(),
        "total_missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "dtypes": df.dtypes.astype(str).to_dict(),
    }
    if "OrderID" in df.columns:
        report["duplicate_order_ids"] = int(df["OrderID"].duplicated().sum())
    return report


def choose_imputation_strategy(series: pd.Series) -> str:
    """
    Decide which imputation strategy is statistically most appropriate
    for a numeric column, based on the proportion of missing values and
    the skewness of the observed (non-missing) values.

    Decision rule used in this project:
      - < 5%  missing  -> row deletion is acceptable (low information loss)
      - 5-20% missing, |skew| < 1 (roughly symmetric) -> mean imputation
      - 5-20% missing, |skew| >= 1 (skewed)            -> median imputation
      - > 20% missing  -> KNN imputation (captures multivariate structure
                           instead of collapsing every missing value to
                           one central statistic)
    """
    missing_frac = series.isna().mean()
    if missing_frac == 0:
        return "none_needed"
    if missing_frac < 0.05:
        return "row_deletion"
    skew = series.dropna().skew()
    if missing_frac <= 0.20:
        return "median" if abs(skew) >= 1 else "mean"
    return "knn"


def impute_numeric_column(df: pd.DataFrame, column: str, strategy: str,
                           knn_neighbor_cols: list | None = None,
                           n_neighbors: int = 5) -> pd.Series:
    """
    Apply the chosen imputation strategy to a single numeric column and
    return the imputed Series (does not mutate df in place).
    """
    series = df[column].copy()
    if strategy == "none_needed" or strategy == "row_deletion":
        return series
    if strategy == "mean":
        return series.fillna(series.mean())
    if strategy == "median":
        return series.fillna(series.median())
    if strategy == "knn":
        cols = knn_neighbor_cols or [column]
        imputer = KNNImputer(n_neighbors=n_neighbors)
        imputed = imputer.fit_transform(df[cols])
        return pd.Series(imputed[:, cols.index(column)], index=df.index)
    raise ValueError(f"Unknown strategy: {strategy}")


def remove_duplicate_rows(df: pd.DataFrame, subset=None) -> tuple[pd.DataFrame, int]:
    """Remove exact duplicate rows (or duplicates on a subset of columns)."""
    before = len(df)
    cleaned = df.drop_duplicates(subset=subset).copy()
    removed = before - len(cleaned)
    return cleaned, removed


def iqr_bounds(series: pd.Series, k: float = 1.5) -> tuple[float, float]:
    """Return (lower_bound, upper_bound) using the IQR rule."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def zscore_outlier_mask(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Return a boolean mask of values whose |z-score| exceeds threshold."""
    z = (series - series.mean()) / series.std(ddof=0)
    return z.abs() > threshold


def winsorize_series(series: pd.Series, lower: float, upper: float) -> pd.Series:
    """Cap (winsorize) a series at the given lower/upper bounds using numpy.clip."""
    return series.clip(lower=lower, upper=upper)
