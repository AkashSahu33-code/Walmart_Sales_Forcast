# Walmart Store Sales Forecasting

Time-series forecasting pipeline predicting weekly department-level sales across 45 Walmart stores using historical sales, markdown promotions, and macroeconomic indicators.

## Problem Statement

Retailers need accurate short-term demand forecasts to plan inventory, staffing, and promotions. This project predicts `Weekly_Sales` for each Store-Department combination using the [Walmart Recruiting - Store Sales Forecasting](https://www.kaggle.com/c/walmart-recruiting-store-sales-forecasting) dataset, with special attention to holiday weeks, which are weighted 5x higher in evaluation since they disproportionately affect retail planning.

## Dataset

| File | Description |
|---|---|
| `train.csv` | Store, Dept, Date, Weekly_Sales, IsHoliday (421,570 rows) |
| `features.csv` | Temperature, Fuel_Price, CPI, Unemployment, 5 anonymized MarkDown columns |
| `stores.csv` | Store Type (A/B/C) and Size |

Merged dataset: **420,212 rows** (after removing ~0.3% invalid negative/zero sales records) spanning **2010-02-05 to 2012-10-26**, across **45 stores** and **81 departments**.

## Approach

1. **Data Cleaning** — merged three source files, removed invalid sales records, imputed missing MarkDown values with 0 (no promotion that week)
2. **Feature Engineering**
   - Individual holiday flags: Super Bowl, Labor Day, Thanksgiving, Christmas (rather than one generic `IsHoliday` flag)
   - Calendar features: month, week, year
   - **Lag features**: previous week (`lag_1`) and 4-week-prior (`lag_4`) sales
   - **Rolling 4-week average** of sales per Store-Department
3. **Modeling** — compared Random Forest, XGBoost, and LightGBM on a time-based (not random) train-test split
4. **Evaluation** — custom **WMAE** (Weighted Mean Absolute Error) matching the official competition metric, weighting holiday weeks 5x
5. **Robustness checks**
   - 5-fold `TimeSeriesSplit` cross-validation to test stability across different time periods
   - Comparison against a naive baseline (last week's sales as the prediction)
   - Comparison with lag features removed, to separate "true" trend/seasonality signal from short-term recency
6. **Explainability** — SHAP summary plots for feature-level interpretation, alongside built-in feature importances

## Results

| Model | WMAE | R² |
|---|---|---|
| Naive baseline (last week's sales) | 1629.11 | — |
| Random Forest (with lag features) | **1446.42** | 0.983 |
| XGBoost | 1462.81 | — |
| LightGBM | 1559.20 | — |
| Random Forest, tuned (RandomizedSearchCV) | 1477.02 | 0.9826 |
| Random Forest, **no lag features** | 1886.16 | — |

**Cross-validated (5-fold TimeSeriesSplit) mean WMAE: 2357.69 (± 967.61)**

## Key Findings

- Lag/rolling features are the dominant predictive signal (~75% feature importance for `lag_1` alone). Without them, the model underperforms even the naive last-week baseline.
- A single time-based train-test split (WMAE 1446) is noticeably more optimistic than 5-fold `TimeSeriesSplit` cross-validation (mean WMAE 2358), which better reflects how the model would perform across different time periods — an important distinction when reporting model performance.
- Hyperparameter tuning optimized for MAE, not WMAE, and produced a marginally worse WMAE than the untuned model — a reminder that the tuning objective must match the actual business evaluation metric.
- Thanksgiving week shows the strongest holiday effect (~40% sales lift); Christmas week shows no lift, consistent with pre-holiday shopping patterns.

## Tech Stack

Python · Pandas · NumPy · Scikit-learn · XGBoost · LightGBM · SHAP · Matplotlib · Seaborn

## Limitations

This model is best suited to short-horizon (1-week-ahead) forecasting, where recent sales history is available. True long-horizon forecasting (e.g., the actual Kaggle competition's held-out future weeks) is a harder problem where lag-based features aren't directly available and would need to rely more on seasonality and external factors.

## Repository Structure

```
├── walmart-sales-forecast.ipynb   # Full analysis and modeling pipeline
├── data/                          # Raw CSV files (not included, see Kaggle link above)
└── README.md
```
