"""
visualization.py
------------------
Reusable plotting functions for Project 1 EDA. Every function saves its
figure to outputs/figures/ and also returns the matplotlib Figure object.
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")


def _save(fig, out_dir, filename):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def plot_numeric_distribution(df, column, out_dir, filename=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df[column], kde=True, ax=ax, color="#4C72B0")
    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Count")
    _save(fig, out_dir, filename or f"dist_{column}.png")
    plt.close(fig)
    return fig


def plot_boxplot(df, column, out_dir, filename=None):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(x=df[column], ax=ax, color="#DD8452")
    ax.set_title(f"Boxplot of {column} (outlier check)")
    _save(fig, out_dir, filename or f"box_{column}.png")
    plt.close(fig)
    return fig


def plot_categorical_counts(df, column, out_dir, filename=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    order = df[column].value_counts().index
    sns.countplot(x=df[column], order=order, ax=ax, color="#55A868")
    ax.set_title(f"Order Counts by {column}")
    ax.tick_params(axis="x", rotation=30)
    _save(fig, out_dir, filename or f"counts_{column}.png")
    plt.close(fig)
    return fig


def plot_time_series(df, date_column, value_column, out_dir, freq="W", filename=None):
    ts = df.copy()
    ts[date_column] = ts[date_column]
    ts = ts.set_index(date_column).resample(freq)[value_column].sum()
    fig, ax = plt.subplots(figsize=(9, 4))
    ts.plot(ax=ax, color="#4C72B0")
    ax.set_title(f"{value_column} Over Time ({freq}-resampled)")
    ax.set_ylabel(value_column)
    _save(fig, out_dir, filename or f"timeseries_{value_column}.png")
    plt.close(fig)
    return fig


def plot_correlation_heatmap(df, columns, out_dir, filename="correlation_heatmap.png"):
    fig, ax = plt.subplots(figsize=(7, 6))
    corr = df[columns].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlation Heatmap (Numeric Features)")
    _save(fig, out_dir, filename)
    plt.close(fig)
    return fig


def plot_grouped_bar(df, group_col, value_col, out_dir, agg="mean", filename=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    grouped = df.groupby(group_col)[value_col].agg(agg).sort_values(ascending=False)
    grouped.plot(kind="bar", ax=ax, color="#8172B2")
    ax.set_title(f"{agg.title()} {value_col} by {group_col}")
    ax.set_ylabel(f"{agg.title()} {value_col}")
    ax.tick_params(axis="x", rotation=30)
    _save(fig, out_dir, filename or f"{agg}_{value_col}_by_{group_col}.png")
    plt.close(fig)
    return fig
