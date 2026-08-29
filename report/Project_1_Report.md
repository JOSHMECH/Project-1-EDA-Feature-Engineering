# Project 1 Report: Advanced EDA & Feature Engineering

## 1. Title
Advanced EDA & Feature Engineering — E-Commerce Orders Dataset

## 2. Introduction
This report documents the process of transforming a raw e-commerce orders dataset into a
mathematically clean, feature-enriched dataset suitable for downstream machine learning
work, completed as Project 1 of the DecodeLabs Data Science Industrial Training.

## 3. Objective
- Assess and document data quality issues.
- Apply statistically appropriate missing-value imputation.
- Detect and treat outliers using IQR and Z-score methods.
- Engineer at least 3 new predictive features.
- Deliver a clean dataset and EDA-driven insights.

## 4. Dataset Description
1,200 real orders extracted from `Dataset_for_Data_Analytics.pdf`, covering the period
2023-01-01 to 2025-06-30. 14 original columns spanning order details (product, quantity,
price), fulfillment (shipping address, payment method, order status, tracking number),
and marketing attribution (coupon code, referral source).

## 5. Methodology
The pipeline follows the required 12-step workflow: import → load → understand → assess
quality → analyze missingness → deduplicate → detect/treat outliers → engineer features
→ EDA → final quality check → save → summarize insights. All logic lives in reusable
`src/` modules (`data_cleaning.py`, `feature_engineering.py`, `visualization.py`) and is
executed end-to-end in `notebooks/Project_1_Analysis.ipynb` (and equivalently in
`run_pipeline.py`).

## 6. Data Preprocessing

**Data quality assessment:** the raw dataset contains **zero missing values** in every
column except `CouponCode` (309 of 1,200 rows, 25.75%), and this missingness is expected
— it simply means no coupon was used, not a data error. There are also **zero duplicate
rows** and **zero duplicate `OrderID`s**.

**Missing-value analysis:** for each of the four core numeric columns (`Quantity`,
`UnitPrice`, `ItemsInCart`, `TotalPrice`), the missing-value fraction was computed and a
decision rule applied (row-deletion under 5%, mean or median imputation between 5-20%
depending on skew, KNN imputation above 20%). All four columns showed 0% missingness, so
no imputation was required for this run. The imputation functions themselves (including a
full `KNNImputer`-based implementation) are implemented and tested in
`src/data_cleaning.py` and ready to apply to any future data from this source with
genuine missing values.

**Duplicate handling:** confirmed 0 exact duplicate rows and 0 duplicate `OrderID`s — no
rows were removed.

**Outlier detection & treatment:** using the IQR rule (`Q1 - 1.5*IQR` to `Q3 + 1.5*IQR`),
8 orders were flagged as outliers in `TotalPrice` (upper bound $3,330.41); the stricter
Z-score test (|z| > 3) flagged none. `UnitPrice`, `Quantity`, and `ItemsInCart` showed no
outliers under either method. Because these 8 high-`TotalPrice` orders are legitimate
bulk/high-value purchases rather than data-entry errors, they were **winsorized (capped)**
at the IQR bounds using `numpy.clip()` rather than deleted — this limits their leverage on
summary statistics while preserving every row of the (already modest) dataset.

## 7. Feature Engineering
Five new features were engineered (exceeding the required minimum of 3):

| Feature | Definition | Reasoning |
|---|---|---|
| `AvgPricePerItem` | `TotalPrice / ItemsInCart` | Captures whole-basket price positioning, which single-line `UnitPrice` can't show |
| `LargeOrderIndicator` | 1 if `Quantity` ≥ 75th percentile | Bulk orders often behave differently (price sensitivity, possible reseller activity) |
| `WeekendOrderIndicator` | 1 if order placed Sat/Sun | Weekend shopping behavior commonly differs from weekday behavior |
| `CouponUsedIndicator` | 1 if `CouponCode` is present | Clean binary signal of promotional responsiveness, replacing a mostly-missing categorical |
| `HighValueOrderIndicator` | 1 if `TotalPrice` ≥ 75th percentile | Flags the orders that matter most to revenue/retention strategy |

## 8. Analysis / EDA
11 charts were produced (`outputs/figures/`), each answering a specific question:
distribution and boxplot of `TotalPrice`/`UnitPrice` (shape and outliers), order counts by
`Product`/`PaymentMethod`/`OrderStatus` (categorical composition), mean `TotalPrice` by
`Product` and total revenue by `ReferralSource` (which segments drive value), a weekly
revenue time series (trend over the 2.5-year window), and a correlation heatmap across all
numeric + engineered features.

## 9. Results
- Cleaned dataset: **1,200 rows × 19 columns** (14 original + 5 engineered), saved to
  `data/processed/clean_dataset.csv`.
- `CouponUsedIndicator`: 74.25% of orders used a coupon.
- `WeekendOrderIndicator`: 29.8% of orders were placed on a weekend.
- `LargeOrderIndicator` / `HighValueOrderIndicator`: both flag ~25-39% of orders as being
  in the top quartile of quantity/value, as designed.

## 10. Visualizations
See `outputs/figures/`: `dist_TotalPrice.png`, `dist_UnitPrice.png`, `box_TotalPrice.png`,
`box_UnitPrice.png`, `counts_Product.png`, `counts_PaymentMethod.png`,
`counts_OrderStatus.png`, `mean_TotalPrice_by_Product.png`,
`sum_TotalPrice_by_ReferralSource.png`, `timeseries_TotalPrice.png`,
`correlation_heatmap.png`.

## 11. Interpretation
`TotalPrice` correlates strongly with `Quantity` and `UnitPrice` (expected, since it's
derived from them) and with the engineered `HighValueOrderIndicator` and
`AvgPricePerItem` (expected, by construction). `WeekendOrderIndicator` and
`CouponUsedIndicator` show only weak correlation with order value — in this dataset,
neither order timing nor coupon usage strongly predicts how much a customer spends per
order. Average order value is nearly identical on weekends ($1,024.40) vs. weekdays
($1,066.08), and between coupon users ($1,057.33) and non-users ($1,043.00) — suggesting
coupons in this dataset function more as an acquisition/attribution channel than a
discount lever that changes basket size.

## 12. Business / Statistical Insights
The most actionable finding is the **combined cancellation (20.83%) + return (20.58%)
rate — over 41% of all orders never result in a completed, kept sale.** This dwarfs any
effect of weekend timing or coupon usage on order value, and would be the natural next
question for a follow-up analysis (e.g., does cancellation/return rate vary by
`PaymentMethod` or `Product`?). `Printer` was the top product by total revenue and
`Instagram` was the top referral source by total revenue.

## 13. Limitations
- This is a training/synthetic-looking dataset (every address uses the same street name,
  and quantity/date ranges look artificially bounded), so findings should be read as a
  **methodology demonstration**, not real operational insight for an actual retailer.
- Because the raw data had no missing values, the imputation logic (mean/median/KNN
  selection) could not be validated against a real missing-data scenario in this run —
  only against the decision-rule logic itself.
- The 75th-percentile thresholds used for `LargeOrderIndicator` and
  `HighValueOrderIndicator` are dataset-relative; they would need to be recalibrated
  (or fixed to business-defined thresholds) before reuse on a different dataset.

## 14. Conclusion
The e-commerce orders dataset was assessed, found to be largely clean at the row level
(no missing numeric values, no duplicates), had its 8 legitimate high-value outliers
winsorized rather than deleted, and was enriched with 5 well-reasoned new features. The
resulting `clean_dataset.csv` is ready to serve as an input to a supervised or
unsupervised modeling pipeline in a future project.
