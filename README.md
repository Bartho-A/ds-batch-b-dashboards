# DS Batch B Dashboards

Four data-science projects (ETL → EDA → model/evaluation → Streamlit dashboard), built as portfolio-ready, reproducible local projects.

## Projects

### 1) [cyber-crime-india-dashboard](./cyber-crime-india-dashboard)
- **Dataset:** `cyber-crime-rates.csv` (29 Indian States/UTs, 2016–2018)
- **Type:** Analytics / EDA dashboard (no ML; small aggregate dataset)
- **Highlights:** national growth +121.6% (2016→2018), top by 2018 cases = Uttar Pradesh, top rate/lakh = Karnataka, largest absolute increase = Karnataka.
- **Run:** `streamlit run cyber-crime-india-dashboard/app.py`

### 2) [ipl-match-analytics](./ipl-match-analytics)
- **Dataset:** `ipl_matches.csv` (577 IPL matches, 2008–2016; 574 modeled)
- **Type:** Pre-match win classifier (leak-safe) + match analytics
- **Modeling:** time split (train 2008–2015 / test 2016). Post-match/leaky columns excluded (`winner`, margins, player-of-match, result, umpires, `dl_applied`). No-result/no-winner rows dropped.
- **Result:** Logistic regression best AUC (0.52) / F1 0.45; accuracy modest (match outcomes are noisy). Dummy accuracy is higher on the imbalanced 2016 test set — reported honestly.
- **Run:** `streamlit run ipl-match-analytics/app.py`

### 3) [aapl-next-close-forecasting](./aapl-next-close-forecasting)
- **Dataset:** `regression_dl.csv` (AAPL OHLCV + indicators; cleaned to 1,993 rows, 2015–2022)
- **Type:** Time-series next-close forecasting (chronological split)
- **Modeling:** junk header row removed; dates parsed/sorted; 80/20 chronological holdout; naive baseline (`next_close = close`).
- **Result:** Naive baseline wins on next-day price level (MAE 2.23, RMSE 2.96, R² 0.95) vs Ridge (RMSE 3.07) and Random Forest (overfit, R² -1.10). Honest baseline result.
- **Run:** `streamlit run aapl-next-close-forecasting/app.py`

### 4) [football-match-outcome](./football-match-outcome)
- **Dataset:** `classification_deep_learning.csv` (5,000 matches)
- **Type:** Pre-match multiclass outcome classifier (Win/Draw/Loss)
- **Modeling:** post-match `goals_scored` and `possession` excluded from the real model (leaky check reported separately). Stratified 80/20 split.
- **Result:** Random Forest best pre-match macro-F1 0.334 / acc 0.335 (marginal over dummy) — pre-match outcome is inherently noisy.
- **Run:** `streamlit run football-match-outcome/app.py`

## Repo structure (per project)
- `data/` — source dataset
- `notebook.ipynb` — ETL → EDA → model/evaluation
- `app.py` — Streamlit dashboard
- `artifacts/` — plots, metrics (`metrics.json`), cleaned data/model outputs
- `requirements.txt` — project dependencies
- `README.md` — problem, data, method, findings, caveats

## Setup
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r <project>/requirements.txt
```

Then run a notebook or the Streamlit app for the project you want.

## Notes
- These are portfolio/demo projects. Leakage controls and honest baselines are documented per project.
- The AAPL and football/IPL results intentionally report modest/naive-baseline outcomes where that is the truthful finding.
