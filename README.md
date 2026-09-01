# Project 1: Advanced EDA & Feature Engineering

## Overview
This project transforms a raw, real e-commerce orders dataset into a mathematically
clean, feature-rich dataset ready for machine learning, following the official
DecodeLabs Project 1 specification (Advanced EDA & Feature Engineering).

## Objective
- Assess data quality (missing values, duplicates, inconsistent categories).
- Choose and justify a missing-value imputation strategy per column (mean / median / KNN).
- Detect outliers using both IQR and Z-score, and treat them appropriately (not blindly).
- Engineer at least 3 new predictive features from the existing columns.
- Produce a clean, ML-ready dataset and clear EDA insights.

## Dataset
`data/raw/ecommerce_orders_raw.csv` — 1,200 real e-commerce orders, extracted and parsed
directly from the supplied `Dataset_for_Data_Analytics.pdf`. Columns: `OrderID`, `Date`,
`CustomerID`, `Product`, `Quantity`, `UnitPrice`, `ShippingAddress`, `PaymentMethod`,
`OrderStatus`, `TrackingNumber`, `ItemsInCart`, `CouponCode`, `ReferralSource`,
`TotalPrice`.

## Technologies Used
Python, pandas, NumPy, matplotlib, seaborn, scipy, scikit-learn (KNNImputer), Jupyter, HTML5, Vanilla CSS, JavaScript.

## Interactive Case Study Web Showcase
Open `index.html` in any modern web browser or serve it directly to view the full interactive case study landing page linked with the author's portfolio at [joshfolio.cv](https://joshfolio.cv).


## Project Structure
```
Project_1_EDA_Feature_Engineering/
├── index.html                         # standalone interactive case study landing page
├── data/
│   ├── raw/ecommerce_orders_raw.csv       # untouched original data
│   └── processed/clean_dataset.csv        # cleaned + feature-engineered output
├── notebooks/Project_1_Analysis.ipynb     # full, executed analysis notebook
├── src/
│   ├── data_cleaning.py                   # quality checks, imputation, outliers
│   ├── feature_engineering.py             # 5 documented new features
│   └── visualization.py                   # reusable plotting functions
├── outputs/
│   ├── figures/                           # 11 saved charts
│   └── tables/pipeline_summary.json       # full run metrics (real numbers)
├── report/Project_1_Report.md
├── run_pipeline.py                        # end-to-end script version of the notebook
├── README.md
└── requirements.txt
```

## Methodology
1. **Data understanding** — shape, dtypes, descriptive statistics.
2. **Data quality assessment** — missing values, duplicates, inconsistent categoricals.
3. **Missing-value analysis** — a documented decision rule (row-deletion <5%, mean/median
   for 5-20% depending on skew, KNN for >20%) is implemented and applied per column.
4. **Duplicate handling** — exact-row and business-key (`OrderID`) duplicate checks.
5. **Outlier detection** — IQR and Z-score computed for all key numeric columns;
   high-value outliers are winsorized (capped), not deleted, to preserve row count.
6. **Feature engineering** — 5 new features with documented business/statistical
   reasoning (see `src/feature_engineering.py`).
7. **EDA** — 11 charts, each tied to a specific business question.
8. **Final save** — `data/processed/clean_dataset.csv`.

## Key Findings
- The dataset had **zero missing values** in any numeric column and **zero duplicate
  rows/OrderIDs** — the only "missing" data was `CouponCode`, which is legitimately blank
  for the 309 orders (25.75%) that didn't use a coupon.
- The IQR method flagged 8 orders as `TotalPrice` outliers (high-value bulk purchases);
  these were winsorized rather than removed.
- Combined order cancellation (20.83%) + return (20.58%) rate is over 41% of all orders —
  the most actionable finding in the dataset.
- Full computed insights are in `outputs/tables/pipeline_summary.json` and
  `report/Project_1_Report.md`.

## How to Run
```bash
cd Project_1_EDA_Feature_Engineering
pip install -r requirements.txt
# Option A: run the notebook
jupyter notebook notebooks/Project_1_Analysis.ipynb
# Option B: run the equivalent script directly
python run_pipeline.py
```

## Results
See `data/processed/clean_dataset.csv` (1,200 rows × 19 columns), `outputs/figures/`
(11 charts), and `report/Project_1_Report.md` for the full write-up.

## Conclusion
The pipeline successfully produces a clean, feature-enriched, ML-ready dataset while
being honest about what the data actually contains — no missing-value or duplicate
problems were fabricated to demonstrate techniques that weren't needed; instead, the
reusable imputation/outlier functions are implemented, documented, and ready to apply
to any future dataset from the same source that does contain such issues.
