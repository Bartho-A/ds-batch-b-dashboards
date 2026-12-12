import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="AAPL Next-Close Forecasting", layout="wide")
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
    df = pd.read_csv(DATA / "regression_dl.csv")
    df.columns = [c.replace("\ufeff", "").strip() for c in df.columns]
    df = df[df["Date"].notna() & (df["Date"].astype(str).str.strip() != "")]
    for c in ["Close","High","Low","Open","Volume","SMA_7","SMA_21","RSI","Pct_Change","Next_Close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", format="%m-%d-%y")
    df = df.dropna(subset=["Date","Close","Next_Close"]).sort_values("Date").reset_index(drop=True)
    return df

@st.cache_data
def load_metrics():
    p = ART / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None

@st.cache_data
def load_pred():
    p = ART / "test_predictions.csv"
    return pd.read_csv(p, parse_dates=["Date"]) if p.exists() else None

@st.cache_resource
def load_model():
    p = ART / "model.joblib"
    if p.exists():
        try:
            return joblib.load(p)
        except Exception:
            pass
    # Fallback: train a simple model if artifact can't be loaded in this runtime.
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    df_train = load().dropna().copy()
    features = ["Close","High","Low","Open","Volume","SMA_7","SMA_21","RSI","Pct_Change"]
    X = df_train[features]
    y = df_train["Next_Close"]
    model = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])
    model.fit(X, y)
    return model

df = load()
metrics = load_metrics()
pred = load_pred()
model = load_model()

st.title("AAPL Next-Close Forecasting")
st.caption("Chronological holdout (last 20% test). Demo only — not investment advice.")

c1,c2,c3,c4 = st.columns(4)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Date range", f"{df['Date'].min().date()} → {df['Date'].max().date()}")
best = metrics["best_model"] if metrics else None
rmse = metrics["results"][best]["rmse"] if metrics else None
c3.metric("Best model", best or "n/a")
c4.metric("Test RMSE", f"{rmse:.3f}" if rmse else "n/a")

tab1, tab2, tab3 = st.tabs(["Overview", "Forecast vs actual", "What-if"])

with tab1:
    fig = px.line(df, x="Date", y=["Close","Next_Close"], title="AAPL close and next close")
    st.plotly_chart(fig, use_container_width=True)
    left,right = st.columns(2)
    left.plotly_chart(px.line(df, x="Date", y=["SMA_7","SMA_21"], title="Moving averages"), use_container_width=True)
    right.plotly_chart(px.line(df, x="Date", y="RSI", title="RSI"), use_container_width=True)

with tab2:
    if metrics:
        st.dataframe(pd.DataFrame(metrics["results"]).T.style.format("{:.4f}"))
    if pred is not None:
        fig2 = px.line(pred, x="Date", y=["Next_Close","pred_best","pred_naive"], title="Test period: actual vs predicted")
        st.plotly_chart(fig2, use_container_width=True)
        pred["abs_error"] = (pred["Next_Close"] - pred["pred_best"]).abs()
        st.plotly_chart(px.line(pred, x="Date", y="abs_error", title="Absolute error (best model)"), use_container_width=True)
    else:
        st.info("Run the notebook to generate test_predictions.csv")
    cols = st.columns(2)
    for col,img,cap in [(cols[0],"actual_vs_pred.png","Actual vs predicted"), (cols[1],"feature_importance.png","Feature importance"), (cols[0],"residuals.png","Residuals"), (cols[1],"close_history.png","Close history")]:
        p = ART / img
        if p.exists():
            col.image(str(p), caption=cap, use_container_width=True)

with tab3:
    st.subheader("Predict next close (model)")
    if model is None:
        st.info("model.joblib not found. Run the notebook first.")
    else:
        last = df.iloc[-1]
        with st.form("pred"):
            close = st.number_input("Close", value=float(last["Close"]))
            open_ = st.number_input("Open", value=float(last["Open"]))
            high = st.number_input("High", value=float(last["High"]))
            low = st.number_input("Low", value=float(last["Low"]))
            volume = st.number_input("Volume", value=float(last["Volume"]))
            sma7 = st.number_input("SMA_7", value=float(last["SMA_7"]))
            sma21 = st.number_input("SMA_21", value=float(last["SMA_21"]))
            rsi = st.number_input("RSI", value=float(last["RSI"]))
            pct = st.number_input("Pct_Change", value=float(last["Pct_Change"]))
            go = st.form_submit_button("Predict")
        if go:
            row = pd.DataFrame([{"Close":close,"High":high,"Low":low,"Open":open_,"Volume":volume,"SMA_7":sma7,"SMA_21":sma21,"RSI":rsi,"Pct_Change":pct}])
            pred_val = float(model.predict(row)[0])
            st.metric("Predicted next close", f"{pred_val:,.2f}")
            st.caption("Naive baseline would predict next close = today's close.")
