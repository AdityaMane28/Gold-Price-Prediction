# Gold Price Forecasting with Multi-Asset Features and Gradient Boosting

An end-to-end machine learning pipeline that forecasts future gold (GLD) prices from historical commodity and financial market data. It uses silver (SLV), crude oil (USO), the S&P 500 (SPX) and the EUR/USD exchange rate as drivers, builds lag and rolling-average features, and trains gradient boosting regressors (XGBoost / CatBoost, with scikit-learn boosting as a built-in fallback).

The project also tests its own results honestly: every model is compared against the naive benchmark "tomorrow's price equals today's price".

> **Key finding:** one-day-ahead forecasts are accurate in absolute terms (about 0.5% average error), but they do **not** beat the naive benchmark. Day-ahead gold returns are very hard to predict from this data. See [Results](#results).

## Contents

- [Dataset](#dataset)
- [Pipeline](#pipeline)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Results](#results)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)
- [Possible extensions](#possible-extensions)
- [Disclaimer](#disclaimer)

## Dataset

Daily data, January 2008 to May 2018 (2,290 trading days), with columns:

| Column | Meaning |
|---|---|
| `Date` | Trading date (`m/d/Y`) |
| `GLD` | Gold ETF price (**target**) |
| `SLV` | Silver ETF price |
| `USO` | Crude oil ETF price |
| `SPX` | S&P 500 index |
| `EUR/USD` | Euro to US dollar exchange rate |

The CSV is not included in this repository. Place your copy of `gld_price_data.csv` in the project folder (next to the notebook).

## Pipeline

1. **Setup and configuration:** imports, seeds, forecast horizon, split sizes. XGBoost and CatBoost are detected automatically.
2. **Load and quality checks:** missing values, duplicates, calendar gaps. A Hampel-style filter finds and replaces isolated EUR/USD one-day spikes (data errors that reverted the next day).
3. **Exploratory analysis:** price history, correlation of levels vs returns, autocorrelation, and a lead-lag check.
4. **Feature engineering (107 features), using only past information:**
   - Daily returns and lagged returns for all five assets
   - GLD price lags (1, 2, 3, 5, 10, 21 days)
   - Rolling averages and price-to-average ratios (5, 10, 21, 63 days), rolling standard deviation
   - Momentum, rolling volatility, RSI(14)
   - Cross-asset ratios (GLD/SLV, GLD/SPX, GLD/USO), return spread, rolling correlations
   - Calendar features
5. **Target and split:** the target is the next-`h`-day log return, converted back to a price. Train / validation / test are split in time order (70 / 15 / 15), with a gap of `h` rows between segments to prevent target leakage.
6. **Baselines and models:** naive persistence, drift, Ridge, and gradient boosting (scikit-learn `GradientBoostingRegressor` and `HistGradientBoostingRegressor`, plus XGBoost and CatBoost when installed).
7. **Hyperparameter tuning:** `RandomizedSearchCV` with `TimeSeriesSplit`.
8. **Walk-forward test evaluation:** models are re-trained roughly every 63 trading days on all data available at that time.
9. **Interpretation:** permutation importance, grouped by asset.
10. **Risk and decision support:** prediction intervals (80% and 95%) and a backtest of a long/flat signal with transaction costs and optional volatility targeting.
11. **Multi-horizon forecasts** (1, 5, 10, 21 trading days), a live forecast for the next trading day, and model export with `joblib`.

## Project structure

```
gold-price-forecasting/
├── README.md
├── requirements.txt
├── gld_price_data.csv                      # you provide this (not committed)
├── gold_price_forecasting_pipeline.ipynb   # notebook with saved outputs
├── gold_price_forecasting_pipeline.html    # same notebook, readable in a browser
├── gold_price_forecasting_pipeline.py      # notebook source in "# %%" cell format
└── artifacts/                              # created when you run the notebook (saved model)
```

## Getting started

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/gold-price-forecasting.git
cd gold-price-forecasting

# 2. Create an environment and install dependencies
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Add the data file
#    copy gld_price_data.csv into this folder

# 4. Run the notebook
jupyter notebook gold_price_forecasting_pipeline.ipynb
```

Use **Kernel > Restart & Run All**. Cells depend on earlier cells, so run them in order. The full run takes a few minutes, mostly in the hyperparameter tuning cell.

The `.py` file is the same code in cell format (`# %%`) for VS Code or Spyder. It calls `display()`, so run it in an IPython environment, or add `from IPython.display import display` at the top when running as a plain script.

## Results

The committed outputs were generated **without XGBoost and CatBoost** (they were not installable in the environment used). They come from scikit-learn's gradient boosting models. Install `xgboost` and `catboost` and re-run to add them; they go through the same tuning and evaluation.

One-day-ahead walk-forward results on the held-out test period (November 2016 to May 2018, 333 forecasts):

| Method | RMSE | MAPE % | R² on returns |
|---|---|---|---|
| Naive (tomorrow = today) | 0.828 | 0.543 | -0.001 |
| HistGradientBoosting | 0.826 | 0.541 | 0.004 |
| GradientBoosting (selected by CV) | 0.831 | 0.544 | -0.008 |
| Ridge | 0.837 | 0.547 | -0.026 |

What this shows:

- Average one-day error is about 0.5%, but every model is within about 1% of the naive RMSE, and direction accuracy is about 49%.
- Lagged returns of silver, oil, the S&P 500 and EUR/USD have almost no correlation with the next day's gold return, and permutation importances are essentially zero.
- A long/flat strategy based on the signal returned -4.4% against +6.4% for buy and hold over the test window, so these forecasts should not be used as a standalone trading signal.
- The 21-day horizon shows a small edge (about 2% lower RMSE than naive, 54% direction accuracy) on a single test window. This is suggestive, not established.
- The 80% and 95% prediction intervals covered 92% and 99.7% of test days. They were calibrated on a more volatile period, so they are conservative. Recalibrate on recent residuals before using them.

## Design decisions

- **Predict returns, not price levels.** Gold trends, and tree models cannot predict outside the range they were trained on. Returns are roughly stationary, and the price forecast is `price_t * exp(predicted_return)`.
- **Benchmark against persistence.** R² on price levels is close to 1 for any method, even the naive one, so it is not evidence of skill. RMSE relative to the naive forecast and R² on returns are the informative measures.
- **No leakage.** Features use only data up to day *t*, splits are chronological with a gap, and the walk-forward evaluation never sees future data.

## Limitations

- The data ends in May 2018 and spans about ten years, so regime changes (rate cycles, crises) are under-represented.
- Only five market series are used. Real yields, the dollar index, volatility indices and central-bank data are not included.
- The backtest uses a simple 5 basis point cost and ignores taxes, liquidity and slippage.
- Results come from a single test window and are not statistically conclusive.

## Possible extensions

- Add macro drivers (real yields, DXY, VIX) and longer history.
- Focus on longer horizons, where the signal looked slightly better.
- Compare XGBoost and CatBoost results against the scikit-learn models shown here.
- Recalibrate prediction intervals with recent residuals or conformal methods.

## Disclaimer

This project is for education and research. It is not investment advice. Past performance does not guarantee future results.

## License

Add a license of your choice (for example MIT) before publishing. Check the terms of the dataset you use before redistributing it.
