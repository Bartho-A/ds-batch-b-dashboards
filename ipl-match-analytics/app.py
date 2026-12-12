import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="IPL Match Analytics", layout="wide")
BASE = Path(__file__).parent
ART = BASE / "artifacts"

def _find_data_dir():
    here = Path(__file__).resolve().parent
    for p in [here.parents[1] / "Datasets", here / "data", here.parent / "data", Path.cwd() / "Datasets", Path.cwd() / "data"]:
        if p.exists():
            return p
    return here / "data"

DATA = _find_data_dir()

@st.cache_data
def load():
    df = pd.read_csv(DATA / "ipl_matches.csv")
    df.columns = [c.strip() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["team1_win"] = (df["winner"] == df["team1"]).astype(int)
    return df

@st.cache_data
def load_metrics():
    p = ART / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None

@st.cache_resource
def load_model():
    p = ART / "model.joblib"
    if p.exists():
        try:
            return joblib.load(p)
        except Exception:
            pass
    # Fallback: retrain a lightweight pre-match model from bundled data.
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    df_train = load().copy()
    df_train = df_train[~((df_train["result"] == "no result") & (df_train["winner"].isna()))].copy()
    df_train["toss_winner_is_team1"] = (df_train["toss_winner"] == df_train["team1"]).astype(int)
    df_train["city"] = df_train["city"].fillna("Unknown")
    df_train["venue"] = df_train["venue"].fillna("Unknown")
    features = ["season","city","team1","team2","toss_winner","toss_decision","venue","toss_winner_is_team1"]
    X = df_train[features]
    y = (df_train["winner"] == df_train["team1"]).astype(int)
    cat = ["city","team1","team2","toss_winner","toss_decision","venue"]
    num = ["season","toss_winner_is_team1"]
    pre = ColumnTransformer([
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), num),
    ])
    model = Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=2000))])
    model.fit(X, y)
    return model

df = load()
metrics = load_metrics()
model = load_model()

st.title("IPL Match Analytics & Win Predictor")
st.caption("2008–2016 IPL matches. Pre-match model only (no post-match leakage).")

# KPIs
c1,c2,c3,c4 = st.columns(4)
c1.metric("Matches", f"{len(df):,}")
c2.metric("Seasons", f"{df['season'].nunique()}")
c3.metric("Teams", f"{pd.unique(pd.concat([df['team1'],df['team2']]).dropna()).size}")
test_acc = metrics["results"][metrics["best_model"]]["accuracy"] if metrics else None
c4.metric("Best test accuracy (2016)", f"{test_acc:.3f}" if test_acc else "n/a")

tab1, tab2, tab3 = st.tabs(["Overview", "Model performance", "Win probability (what-if)"])

with tab1:
    left,right = st.columns(2)
    left.subheader("Matches per season")
    left.bar_chart(df.groupby("season").size())
    right.subheader("Top venues (by matches)")
    right.bar_chart(df["venue"].value_counts().head(10))

    left2,right2 = st.columns(2)
    left2.subheader("Toss decision")
    left2.bar_chart(df["toss_decision"].value_counts())
    wins = df.dropna(subset=["winner"]).copy()
    top_teams = wins["winner"].value_counts().head(10)
    right2.subheader("Top winning teams")
    right2.bar_chart(top_teams)

    st.subheader("Match browser")
    seasons = sorted(df["season"].dropna().unique().tolist())
    season = st.selectbox("Season", ["All"] + [str(s) for s in seasons])
    view = df if season=="All" else df[df["season"].astype(str)==season]
    st.dataframe(view[["season","date","city","team1","team2","toss_winner","toss_decision","winner","result"]].sort_values(["season","date"], ascending=[False, False]), use_container_width=True)

with tab2:
    if metrics:
        res = pd.DataFrame(metrics["results"]).T
        st.subheader("Results (test = 2016 season)")
        st.dataframe(res.style.format("{:.3f}"))
        st.caption(f"Best model: {metrics['best_model']}. Trained on 2008–2015, tested on 2016 (time split, no leakage).")
    else:
        st.info("metrics.json not found. Run the notebook to generate artifacts.")
    cols = st.columns(2)
    for col, img, cap in [(cols[0],"confusion_matrix.png","Confusion matrix"), (cols[1],"feature_importance.png","Feature importance / coefficients"), (cols[0],"matches_per_season.png","Matches per season"), (cols[1],"top_teams.png","Top teams by wins")]:
        p = ART / img
        if p.exists():
            col.image(str(p), caption=cap, use_container_width=True)

with tab3:
    st.subheader("Pre-match win probability for Team 1")
    if model is None:
        st.info("Model artifact not found. Run the notebook to generate artifacts/model.joblib.")
    else:
        teams = sorted(pd.unique(pd.concat([df["team1"],df["team2"]]).dropna()).tolist())
        venues = sorted(df["venue"].dropna().unique().tolist())
        cities = sorted(df["city"].dropna().unique().tolist())
        with st.form("predict"):
            c1,c2 = st.columns(2)
            season_in = c1.selectbox("Season", sorted(df["season"].unique().tolist()), index=len(sorted(df["season"].unique().tolist()))-1)
            city_in = c2.selectbox("City", ["Unknown"] + cities)
            team1_in = c1.selectbox("Team 1", teams, index=0)
            team2_in = c2.selectbox("Team 2", teams, index=min(1,len(teams)-1))
            toss_winner_in = c1.selectbox("Toss winner", [team1_in, team2_in])
            toss_decision_in = c2.selectbox("Toss decision", ["bat","field"])
            venue_in = st.selectbox("Venue", venues)
            go = st.form_submit_button("Estimate")
        if go:
            row = pd.DataFrame([{
                "season": season_in,
                "city": city_in if city_in != "Unknown" else None,
                "team1": team1_in,
                "team2": team2_in,
                "toss_winner": toss_winner_in,
                "toss_decision": toss_decision_in,
                "venue": venue_in,
                "toss_winner_is_team1": int(toss_winner_in == team1_in),
            }])
            try:
                prob = float(model.predict_proba(row)[0][1])
                st.metric("P(Team 1 wins)", f"{prob:.1%}")
                st.write(f"Estimated chance that **{team1_in}** beats **{team2_in}**: **{prob:.1%}** (pre-match features only).")
            except Exception as e:
                st.error(f"Could not score this input: {e}")
                st.caption("Tip: run the notebook to regenerate the model with the same feature schema.")
