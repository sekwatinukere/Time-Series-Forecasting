# Forecasting with Baselines, ARIMA and Machine Learning: A Walk-Forward Comparison

**Project:** Time Series Forecasting
**Stack:** Python, statsmodels, scikit-learn

> **Data and model note.** Results come from two **simulated** monthly series of 360 observations (seeds 7 and 11), because no market or economic data was reachable where this was run. Also, `statsmodels` could not be installed there, so the "ARIMA-lite" and "SARIMA-lite" rows below are an **autoregression on differenced data (numpy fallback)**, not full ARIMA/SARIMA with moving-average terms. The code uses statsmodels automatically when it is installed, but that path was **not executed** for this report. The results show what the pipeline does and why walk-forward validation matters. They are not claims about real data.

## 1. Question

Do ARIMA and machine-learning models beat simple baselines for forecasting a financial or economic series, once evaluation is done properly? And how does the answer change with the forecast horizon and with the kind of series?

## 2. Data

Two simulated monthly series, 1996-01 onward:

- **Macro index.** Linear trend (0.15 per month) + fixed seasonal pattern (amplitude about ±4) + AR(2) noise (coefficients 0.6, 0.2, innovation sd 1). It has real structure for models to find.
- **Random-walk log price.** Log price with drift 0.006 and monthly volatility 0.05. By construction the best forecast is the last value plus drift.

Two series with opposite properties show both outcomes: a case where modelling helps and a case where it should not.

## 3. Method

**Walk-forward validation.** The first 60% of each series (216 months) is the initial training window. For each of the 144 remaining months the model sees only data up to that month, forecasts 1, 3 and 12 steps ahead, then the window expands by one month. Models are refit every 6 months; between refits the latest data is still used to form forecasts. No future information is used at any step.

**Models.**
- *Baselines:* naive (last value), seasonal naive (value 12 months before the target), drift (last value plus average historical change), 12-month moving average.
- *ARIMA family:* statsmodels ARIMA and SARIMA (order by AIC on the first window; seasonal part (0,1,1,12)). In this report: the numpy fallback, an AR(p) on first differences ("ARIMA-lite") or on 12-month differences ("SARIMA-lite"), with p chosen by AIC.
- *ML:* Ridge, Random forest (200 trees), Gradient boosting (150 shallow trees). Direct strategy: one model per horizon. The target is the **change** from the last value, and features are the previous 11 values relative to the current one, the 12-month mean, the last change, and sine/cosine of the target's calendar month. Predicting changes lets tree models handle trending series, which they cannot extrapolate in levels.

**Metrics.** RMSE and MAE; MASE (MAE divided by the in-sample MAE of the h-step naive forecast, so values below 1 beat naive); and the Diebold-Mariano test with Harvey's small-sample correction, comparing each model with the **best baseline at that horizon** under squared-error loss.

**Leakage check.** The same Random forest and features are scored with shuffled 5-fold CV and with time-ordered 5-split CV.

## 4. Results

### 4.1 Macro index (trend + seasonality + AR noise)

RMSE (lower is better). Test origins: 144 at h=1, 142 at h=3, 133 at h=12.

| Model | h = 1 | h = 3 | h = 12 |
|---|---|---|---|
| Naive | 1.773 | 4.061 | 2.770 |
| Seasonal naive | 2.724 | **2.716** | 2.770 |
| Drift | **1.769** | 4.053 | **1.963** |
| Moving average (12) | 3.126 | 3.297 | 4.290 |
| ARIMA-lite | 1.505 | 2.984 | 2.367 |
| SARIMA-lite | 1.402 | 1.791 | 2.079 |
| Ridge | 1.087 | **1.446** | **1.772** |
| Random forest | **1.049** | 1.493 | 1.863 |
| Gradient boosting | 1.059 | 1.521 | 1.847 |

Bold marks the best baseline (in the baseline rows) and the best model overall (in the ML rows).

![RMSE macro](figures/rmse_macro_index.png)
![Forecasts macro](figures/forecasts_macro_index.png)

- **1 step:** Random forest cut RMSE by 41% versus the best baseline (1.049 vs 1.769). The three ML models were within 0.04 of each other. MASE was about 0.58 to 0.60, against 1.04 for drift.
- **3 steps:** Ridge was best, 47% below the best baseline (1.446 vs 2.716). The SARIMA-lite fallback (1.791) also beat all baselines.
- **12 steps:** gains shrink. Ridge improved on the drift baseline by about 10% (1.772 vs 1.963, DM p = 0.051). Random forest (p = 0.275) and Gradient boosting (p = 0.215) were not significantly better. SARIMA-lite was significantly *worse* than drift (p = 0.018).
- All ML models and both fallback ARIMA variants beat the best baseline significantly at h = 1 (DM p < 0.001). At h = 3, SARIMA-lite and the ML models did (p < 0.001), while ARIMA-lite did not.

### 4.2 Random-walk log price

| Model | h = 1 | h = 3 | h = 12 |
|---|---|---|---|
| Naive | 0.054 | 0.096 | 0.205 |
| Drift (best baseline) | **0.053** | **0.092** | **0.179** |
| ARIMA-lite | 0.053 | 0.092 | 0.180 |
| SARIMA-lite | 0.069 | 0.126 | 0.199 |
| Ridge | 0.053 | 0.094 | 0.181 |
| Random forest | 0.054 | 0.096 | 0.183 |
| Gradient boosting | 0.055 | 0.098 | 0.195 |

(Seasonal naive and the moving average were also worse: for example 0.201 and 0.122 at h = 1.)

![RMSE random walk](figures/rmse_random_walk_log_price.png)

No model beat drift at any horizon: every Diebold-Mariano p-value for ARIMA-lite and the ML models was above 0.1 (and the models were never better, only equal or slightly worse). Models that assume seasonality (SARIMA-lite, seasonal naive, moving average) were significantly worse at h = 1 and 3 (p ≤ 0.008), and SARIMA-lite was still significantly worse at h = 12 (p = 0.002). Extra flexibility found nothing real to fit and added estimation noise.

### 4.3 Why walk-forward matters: shuffled vs time-ordered CV

| Series | Shuffled K-fold RMSE | Time-ordered CV RMSE | Shuffled is too optimistic by |
|---|---|---|---|
| Macro index | 1.017 | 1.048 | about 3% |
| Random-walk log price | 0.050 | 0.053 | about 6% |

Shuffled CV trains on observations from after the test points, which no real forecaster could do. The gap here is modest because the features are lag differences, but it is consistent in direction. With stronger trends, overlapping targets or heavier feature engineering it can be much larger.

## 5. Discussion

1. **Match the model to the structure.** ML helped where the series had trend, seasonality and short memory, and did nothing where the series was a random walk. Asset prices are close to the second case, so beating a naive or drift forecast on prices is hard.
2. **Baselines are not optional.** On the macro series the best baseline changed with the horizon (drift at 1 and 12 steps, seasonal naive at 3). Judging a model against only one baseline would have been misleading.
3. **Gains decay with horizon.** The 41% to 47% improvement at 1 to 3 steps fell to about 10% at 12 steps and became borderline significant.
4. **Complexity is not skill.** On the macro series the simple Ridge model matched or beat Gradient boosting at 3 and 12 steps (and was within 0.03 at 1 step). On the random walk, Gradient boosting was the weakest of the non-seasonal models at every horizon.
5. **Significance testing guards against over-reading small differences.** On the random walk, RMSEs of 0.053 vs 0.054 look different, but the DM test shows they are indistinguishable.

## 6. Limitations

- **Simulated data with known structure.** The ranking partly reflects how the series were generated (the ML features include lags and calendar month, which match the simulation). Real data may behave differently.
- **Fallback instead of ARIMA.** "ARIMA-lite" has no moving-average terms and does not model seasonality explicitly except through 12-month differencing. Full SARIMA with MA terms could narrow the gap to ML. The statsmodels code path is untested in this report.
- **Single realisation and fixed hyperparameters.** One random draw per series and no tuning. Different seeds would change individual numbers.
- **Best baseline chosen on the test data.** Picking the best baseline after seeing results favours the baseline, so the DM tests are conservative against the models.
- **Overlapping forecast errors.** Multi-step errors are autocorrelated. The Diebold-Mariano test accounts for this, but p-values at h = 12 rest on only 133 overlapping observations.
- Point forecasts only: no prediction intervals.

## 7. Next steps

Run on real series (CPI, unemployment, industrial production, JSE or S&P returns); use full statsmodels SARIMA; add exogenous predictors; tune hyperparameters inside the walk-forward loop (nested validation); add prediction intervals and probabilistic scoring; try an ETS/Theta benchmark and forecast combinations.

## References

- Hyndman, R. and Athanasopoulos, G. Forecasting: Principles and Practice (3rd ed.).
- Diebold, F. and Mariano, R. (1995). Comparing predictive accuracy.
- Harvey, D., Leybourne, S. and Newbold, P. (1997). Testing the equality of prediction mean squared errors.
- Bergmeir, C. and Benítez, J. (2012). On the use of cross-validation for time series predictor evaluation.
