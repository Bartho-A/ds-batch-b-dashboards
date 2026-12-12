# IPL Match Analytics & Win Predictor

## Problem
Explore IPL match outcomes (2008–2016) and build a leak-safe pre-match model to estimate whether **Team 1** wins.

## Dataset
- `ipl_matches.csv` (577 matches, 2008–2016 seasons)
- Columns include season, city/venue, teams, toss, result/winner, and post-match fields (win margins, player of match).

## ETL
- Cleaned column names/types; parsed dates; normalized team names as-is.
- Dropped 3 no-result matches with no winner (574 matches used for modeling).
- **Leakage control (important):** excluded post-match fields from the model: `winner`, `win_by_runs`, `win_by_wickets`, `player_of_match`, `result`, `umpire*`, `dl_applied`.
- Target: `team1_win` = 1 if winner == team1 else 0.

## EDA highlights
- Matches per season, top venues/teams, toss decision patterns.
- Toss winner and venue show some association, but match outcome remains noisy (realistic).

## Models (time-based split: train seasons 2008–2015, test season 2016)
| Model | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|
| Dummy (most frequent) | see artifacts/metrics.json |  |  |
| Logistic Regression | see artifacts/metrics.json |  |  |
| Random Forest (best) | see artifacts/metrics.json |  |  |

(Exact values are saved in `artifacts/metrics.json` after running the notebook/script.)

## How to run
```bash
cd /Users/bartholomeowayinbilaa-obe/Desktop/Projects
source .venv/bin/activate
pip install -r Practice/ipl-match-analytics/requirements.txt
jupyter lab Practice/ipl-match-analytics/notebook.ipynb
streamlit run Practice/ipl-match-analytics/app.py
```

## Notes / caveats
- This is a **pre-match** model using only information available before play; it intentionally avoids post-match leakage.
- Accuracy is modest — cricket outcomes are highly uncertain; use as an analytical demo, not betting advice.
- Team name changes/franchises are not harmonized beyond the source data.
