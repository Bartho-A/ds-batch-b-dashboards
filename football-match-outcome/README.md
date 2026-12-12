# Football Match Outcome Classification

## Problem
Predict football match outcome (Win / Draw / Loss) from match context.

## Dataset
- `classification_deep_learning.csv` (5,000 matches)
- Fields: match datetime, home/away team, weather, home-team-fav, derby flag, attendance, referee, goals_scored, possession, result.

## ETL
- Cleaned column names and attendance (removed formatting), parsed mixed datetime formats.
- Extracted calendar features (month/day-of-week/hour) from match time.
- Handled missing/corrupt values defensively.

## Leakage control (critical)
- `goals_scored` and `possession` are **post-match** information. They were **excluded** from the pre-match model to avoid leakage.
- The notebook also reports a (leaky) check showing why those columns must not be used for pre-match prediction.

## Models (80/20 stratified split)
| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Dummy (most frequent) | see artifacts/metrics.json |  |
| Logistic Regression | see artifacts/metrics.json |  |
| Random Forest (best pre-match) | see artifacts/metrics.json |  |

(Exact values in `artifacts/metrics.json`.)

## How to run
```bash
cd /Users/bartholomeowayinbilaa-obe/Desktop/Projects
source .venv/bin/activate
pip install -r Practice/football-match-outcome/requirements.txt
jupyter lab Practice/football-match-outcome/notebook.ipynb
streamlit run Practice/football-match-outcome/app.py
```

## Notes / caveats
- Pre-match outcome is inherently noisy; modest accuracy is expected.
- Attendance was cleaned from formatted strings; verify source definitions for production use.
- For a stronger model: team ratings/form, injuries, Elo, home/away splits, and calibrated probabilities.
