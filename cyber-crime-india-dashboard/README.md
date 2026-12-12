# Cyber Crime in India (2016–2018) — EDA Dashboard

## Problem
Understand how cyber crime cases vary across Indian States/UTs and how they changed from 2016 to 2018, using official summary statistics (counts, population, rate per lakh).

## Dataset
- `cyber-crime-rates.csv` (29 States/UTs, 7 columns)
- Columns: State/UT, cases in 2016/2017/2018, % share (2018), mid-year projected population in lakhs (2018), rate of total cyber crimes per lakh (2018).
- Source note: values are as provided in the dataset (NCRB-style summary). Small UT counts can swing rates.

## ETL
- Normalized column names; coerced numeric fields; validated row totals/shares.
- Added derived metrics: 2016→2018 absolute change, % change, and 3-year total.

## EDA highlights
- Cyber-crime volume is concentrated in a few large states (by absolute cases), while rate-per-lakh highlights smaller states/UTs differently.
- Most states show growth from 2016 to 2018 (see trend and growth charts).

## Deliverables
- `notebook.ipynb` — ETL + EDA + charts + exported artifacts/metrics.
- `app.py` — Streamlit dashboard for exploring rankings, trends, and growth.
- `artifacts/` — saved figures and `metrics.json` summary.

## How to run
```bash
cd /Users/bartholomeowayinbilaa-obe/Desktop/Projects
source .venv/bin/activate
pip install -r Practice/cyber-crime-india-dashboard/requirements.txt
jupyter lab Practice/cyber-crime-india-dashboard/notebook.ipynb
streamlit run Practice/cyber-crime-india-dashboard/app.py
```

## Notes / caveats
- This is a small (29-row) aggregate dataset, so the project is an **analytics/visualization** piece (no ML model).
- "Rate per lakh" and "share" are contextualised by population; compare absolute counts and rates together.
