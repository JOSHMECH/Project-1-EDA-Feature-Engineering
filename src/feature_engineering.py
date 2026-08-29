"""
feature_engineering.py
-----------------------
Feature engineering functions for the e-commerce orders dataset.

Each function creates ONE new predictive feature and documents the
business/statistical reasoning behind it in its docstring.
"""

import pandas as pd


def add_avg_price_per_item(df: pd.DataFrame) -> pd.DataFrame:
    """
    AvgPricePerItem = TotalPrice / ItemsInCart

    Reasoning: UnitPrice reflects the price of the single product on the
    order line, but ItemsInCart reflects the customer's whole basket
    (which may include other items not itemized on this row). Average
    price per item in the cart is a useful proxy for whether a customer's
    overall basket skews toward premium or budget purchasing, which
    UnitPrice alone cannot capture.
    """
    df = df.copy()
    df["AvgPricePerItem"] = (df["TotalPrice"] / df["ItemsInCart"]).round(2)
    return df


def add_large_order_indicator(df: pd.DataFrame, quantity_threshold: int | None = None) -> pd.DataFrame:
    """
    LargeOrderIndicator = 1 if Quantity >= 75th percentile of Quantity, else 0

    Reasoning: Large-quantity orders (bulk purchases) often behave
    differently from single-item purchases -- they may be more price
    sensitive, more likely to involve a coupon, or more likely to be
    B2B/reseller activity. Flagging them lets downstream models treat
    this segment distinctly instead of only seeing a raw quantity count.
    """
    df = df.copy()
    threshold = quantity_threshold or df["Quantity"].quantile(0.75)
    df["LargeOrderIndicator"] = (df["Quantity"] >= threshold).astype(int)
    return df


def add_weekend_order_indicator(df: pd.DataFrame, date_column: str = "Date") -> pd.DataFrame:
    """
    WeekendOrderIndicator = 1 if the order was placed on a Saturday or
    Sunday, else 0.

    Reasoning: Weekend shopping behavior (browsing time, impulse buys,
    leisure spending) commonly differs from weekday shopping behavior.
    This binary flag lets models and EDA separate the two regimes
    without needing the full calendar date.
    """
    df = df.copy()
    dt = pd.to_datetime(df[date_column])
    df["WeekendOrderIndicator"] = dt.dt.dayofweek.isin([5, 6]).astype(int)
    return df


def add_coupon_used_indicator(df: pd.DataFrame, coupon_column: str = "CouponCode") -> pd.DataFrame:
    """
    CouponUsedIndicator = 1 if a coupon code was applied to the order, else 0

    Reasoning: Coupon usage is a strong behavioral signal of
    price-sensitivity and promotional responsiveness. Converting the
    (mostly-missing / categorical) CouponCode column into a clean binary
    flag makes this signal directly usable by models that don't handle
    missing categorical values well.
    """
    df = df.copy()
    df["CouponUsedIndicator"] = df[coupon_column].notna().astype(int)
    return df


def add_high_value_order_indicator(df: pd.DataFrame, total_price_threshold: float | None = None) -> pd.DataFrame:
    """
    HighValueOrderIndicator = 1 if TotalPrice >= 75th percentile of
    TotalPrice, else 0.

    Reasoning: High-value orders disproportionately matter to revenue
    and are often the target of retention/loyalty strategies. Flagging
    them explicitly lets EDA and models quickly separate "whale" orders
    from typical orders instead of relying on the raw, right-skewed
    TotalPrice distribution.
    """
    df = df.copy()
    threshold = total_price_threshold or df["TotalPrice"].quantile(0.75)
    df["HighValueOrderIndicator"] = (df["TotalPrice"] >= threshold).astype(int)
    return df


def engineer_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all engineered features in sequence and return the result."""
    df = add_avg_price_per_item(df)
    df = add_large_order_indicator(df)
    df = add_weekend_order_indicator(df)
    df = add_coupon_used_indicator(df)
    df = add_high_value_order_indicator(df)
    return df
