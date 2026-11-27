# Time Series Forecasting: Baselines vs ARIMA vs Machine Learning

Compares simple baselines, ARIMA/SARIMA and machine-learning forecasters on a financial or economic series using **expanding-window walk-forward validation**, so every forecast uses only data that would have been available at the time.

**Stack:** Python · statsmodels · scikit-learn (plus NumPy, pandas, SciPy, Matplotlib)

## What it does

| Area | Detail |
|---|---|
| Baselines | Naive, seasonal naive, drift, 12-month moving average |
| ARIMA | ARIMA and SARIMA via `statsmodels` (order chosen by AIC on the first training window); numpy AR fallback if statsmodels is absent |
| ML | Ridge, Random forest, Gradient boosting using the *direct* multi-step strategy (one model per horizon) on lag, rolling-mean and calendar features |
| Validation | Expanding window, 60% initial train, one forecast origin per period, refit every 6 periods, horizons 1, 3 and 12 |
| Metrics | RMSE, MAE, MASE, and the Diebold-Mariano test against the best baseline |
| Leakage check | Shuffled K-fold vs time-ordered CV on the same model, to show how random CV flatters time series |

## Quick start

```bash
git clone <your-repo-url>
cd ts-forecasting
pip install -r requirements.txt

python src/forecast.py --demo      # two simulated series, offline
python src/forecast.py --csv data/series.csv --col value --horizons 1 3 12
```

CSV format: first column is the date (monthly), remaining columns are series. Any FRED download works (e.g. CPI, unemployment, industrial production). For share prices, forecast log prices or returns.

Outputs: `figures/` (charts), `results/` (metrics CSVs, summary JSON, console log).

## Repo layout

```
src/forecast.py   # all code
figures/          # generated charts
results/          # generated metrics
REPORT.md         # research report
requirements.txt
```

## Key finding

**Important:** results below come from two *simulated* series and from the numpy AR fallback in place of full statsmodels ARIMA (statsmodels could not be installed where this was run). They test the pipeline; they are not findings about real economic data.

- **When there is structure to learn, ML wins.** On a simulated trend + seasonal + AR series, ML models cut 1-step RMSE by about 40% against the best baseline (1.05 vs 1.77) and the difference was highly significant (Diebold-Mariano p < 0.001). At 12 steps the gain shrank to about 10% and was borderline (p = 0.051).
- **When there is nothing to learn, nothing wins.** On a simulated random walk, no model beat the drift baseline at any horizon (all DM p > 0.1); seasonal models were significantly *worse* at 1 and 3 steps. Complex models add noise, not skill.
- **Random K-fold CV was optimistic** by 3% to 6% in RMSE versus time-ordered validation.

Full details in `REPORT.md`.

## Caveats

- Demo series are simulated with a known structure, so the ranking partly reflects how they were built.
- One realisation per series, fixed hyperparameters, no tuning.
- Run with statsmodels installed to get true ARIMA/SARIMA. The fallback is an autoregression on differenced data, with no moving-average terms.
- Educational project, not investment advice.
