# AAPL Next-Close Forecasting

## Problem
Forecast the next trading day's closing price for AAPL using historical OHLCV and simple technical indicators.

## Dataset
- `regression_dl.csv` (AAPL daily prices; cleaned to 1,993 rows, 2015-02-02 → 2022-12-29)
- Features: Date, Open/High/Low/Close/Volume, SMA_7, SMA_21, RSI, Pct_Change. Target: `Next_Close`.

## ETL
- Removed the junk second header row (`AAPL,AAPL,...`) and blank date row.
- Coerced numeric types, parsed dates, sorted chronologically.
- **Time-based split** (no shuffle): train 80% earliest, test 20% latest.

## Models (baselines, time-based holdout)
| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Naive (next close = today's close) | 2.234 | 2.957 | 0.948 |
| Ridge | 2.369 | 3.065 | 0.944 |
| Random Forest | 14.780 | 18.731 | -1.097 |

(Values also saved in `artifacts/metrics.json`.)

## Findings
- The **naive baseline** (tomorrow = today’s close) performs best on this holdout — a common result for next-day price levels. This is an honest baseline signal, not a failure of the pipeline.
- Random Forest overfit/failed to generalize on this chronological split (negative R²).
- Next steps: predict **returns/log-returns** instead of price level, add walk-forward CV, and add lag/volatility features.

## How to run
```bash
cd /Users/bartholomeowayinbilaa-obe/Desktop/Projects
source .venv/bin/activate
pip install -r Practice/aapl-next-close-forecasting/requirements.txt
jupyter lab Practice/aapl-next-close-forecasting/notebook.ipynb
streamlit run Practice/aapl-next-close-forecasting/app.py
```

## Notes / caveats
- Demonstration on a single ticker/period, **not investment advice**.
- Chronological split only (no shuffle) to avoid time leakage.
