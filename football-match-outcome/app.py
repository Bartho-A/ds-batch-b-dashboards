import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Football Match Outcome", layout="wide")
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
    df = pd.read_csv(DATA / "classification_deep_learning.csv")
    df.columns = [c.replace("\ufeff", "").strip() for c in df.columns]
    df["attendance"] = pd.to_numeric(df["attendance"].astype(str).str.replace('"','', regex=False).str.replace(',','', regex=False).str.strip(), errors="coerce")
    df["match_datetime"] = pd.to_datetime(df["match_datetime"], errors="coerce", format="mixed")
    df["month"] = df["match_datetime"].dt.month
    df["dow"] = df["match_datetime"].dt.dayofweek
    df["hour"] = df["match_datetime"].dt.hour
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
            # Fall back to retraining when the saved artifact is incompatible
            # with the deployed Python/scikit-learn version.
            pass
    # Train a lightweight pre-match model from bundled data (no leakage).
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    df_train = load().dropna(subset=["result"]).copy()
    features = ["home_team", "away_team", "weather", "is_home_team_fav", "is_derby_match",
                "attendance", "referee", "month", "dow", "hour"]
    cat = ["home_team", "away_team", "weather", "referee", "is_home_team_fav", "is_derby_match"]
    num = ["attendance", "month", "dow", "hour"]
    X = df_train[features]
    y = df_train["result"]
    pre = ColumnTransformer([
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), num),
    ])
    model = Pipeline([("pre", pre), ("model", RandomForestClassifier(
        n_estimators=400, random_state=42, min_samples_leaf=2, n_jobs=-1))])
    model.fit(X, y)
    return model

df = load()
metrics = load_metrics()
model = load_model()

st.title("Football Match Outcome Classification")
st.caption("Pre-match model only — goals_scored/possession excluded as post-match leakage.")

c1,c2,c3,c4 = st.columns(4)
c1.metric("Matches", f"{len(df):,}")
c2.metric("Teams", f"{pd.unique(pd.concat([df['home_team'],df['away_team']]).dropna()).size}")
best = metrics["best_model"] if metrics else None
acc = metrics["results"][best]["accuracy"] if metrics else None
c3.metric("Best model (pre-match)", best or "n/a")
c4.metric("Test accuracy", f"{acc:.3f}" if acc else "n/a")

tab1, tab2, tab3 = st.tabs(["Overview", "Model performance", "Predict outcome"])

with tab1:
    left,right = st.columns(2)
    left.subheader("Outcome distribution")
    left.bar_chart(df["result"].value_counts())
    right.subheader("Weather")
    right.bar_chart(df["weather"].value_counts())
    left2,right2 = st.columns(2)
    left2.subheader("Home team favourite")
    left2.bar_chart(df["is_home_team_fav"].astype(str).value_counts())
    right2.subheader("Matches by home team")
    right2.bar_chart(df["home_team"].value_counts())
    st.dataframe(df[["match_datetime","home_team","away_team","weather","is_home_team_fav","is_derby_match","attendance","referee","result"]].head(200), use_container_width=True)

with tab2:
    if metrics:
        st.dataframe(pd.DataFrame(metrics["results"]).T.style.format("{:.4f}"))
        st.caption("Leakage check: a model using goals_scored/possession is reported separately in metrics (for illustration only).")
        if "leakage_check" in metrics:
            st.json(metrics["leakage_check"])
    cols = st.columns(2)
    for col,img,cap in [(cols[0],"confusion_matrix.png","Confusion matrix (pre-match)"), (cols[1],"feature_importance.png","Feature importance"), (cols[0],"outcome_distribution.png","Outcome distribution"), (cols[1],"attendance_by_result.png","Attendance by result")]:
        p = ART / img
        if p.exists():
            col.image(str(p), caption=cap, use_container_width=True)

with tab3:
    st.subheader("Pre-match prediction")
    if model is None:
        st.info("model.joblib not found. Run the notebook to generate artifacts.")
    else:
        teams = sorted(pd.unique(pd.concat([df["home_team"],df["away_team"]]).dropna()).tolist())
        referees = sorted(df["referee"].dropna().unique().tolist())
        weathers = sorted(df["weather"].dropna().unique().tolist())
        with st.form("pred"):
            c1,c2 = st.columns(2)
            home = c1.selectbox("Home team", teams, index=0)
            away = c2.selectbox("Away team", teams, index=min(1,len(teams)-1))
            weather = c1.selectbox("Weather", weathers)
            referee = c2.selectbox("Referee", referees)
            fav = c1.selectbox("Home team favourite?", [True, False])
            derby = c2.selectbox("Derby match?", [False, True])
            attendance = c1.number_input("Attendance (k)", min_value=0.0, max_value=100.0, value=float(df["attendance"].median()))
            month = c2.slider("Month", 1, 12, 6)
            dow = c2.slider("Day of week (0=Mon)", 0, 6, 5)
            hour = c2.slider("Hour", 0, 23, 15)
            go = st.form_submit_button("Predict")
        if go:
            row = pd.DataFrame([{"home_team":home,"away_team":away,"weather":weather,"is_home_team_fav":fav,"is_derby_match":derby,
                                 "attendance":attendance,"referee":referee,"month":month,"dow":dow,"hour":hour}])
            try:
                proba = model.predict_proba(row)[0]
                classes = model.classes_
                out = pd.DataFrame({"outcome": classes, "probability": proba}).sort_values("probability", ascending=False)
                st.dataframe(out.style.format({"probability":"{:.2%}"}), use_container_width=True)
                top = out.iloc[0]
                st.metric("Most likely", f"{top['outcome']}", f"{top['probability']:.1%}")
            except Exception as e:
                st.error(f"Could not score this input: {e}")
