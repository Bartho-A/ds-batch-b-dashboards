import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="India Cyber Crime Dashboard", layout="wide")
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
    df = pd.read_csv(DATA / "cyber-crime-rates.csv")
    df.columns = [c.strip() for c in df.columns]
    rename = {
        "State/U": "state",
        "2016": "cases_2016",
        "2017": "cases_2017",
        "2018": "cases_2018",
        "Percentage Share of State/UT(2018)": "share_2018_pct",
        "Mid-Year Projected Population (in Lakhs) (2018)+": "population_lakhs_2018",
        "Rate of Total Cyber Crimes (2018)++": "rate_per_lakh_2018",
    }
    df = df.rename(columns=rename)
    for c in ["cases_2016", "cases_2017", "cases_2018", "share_2018_pct", "population_lakhs_2018", "rate_per_lakh_2018"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["change_2016_2018"] = df["cases_2018"] - df["cases_2016"]
    df["pct_change_2016_2018"] = (df["change_2016_2018"] / df["cases_2016"].replace({0: pd.NA})) * 100
    df["total_2016_2018"] = df["cases_2016"] + df["cases_2017"] + df["cases_2018"]
    return df

@st.cache_data
def load_metrics():
    p = ART / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None

df = load()
metrics = load_metrics()

st.title("Cyber Crime in India (2016–2018)")
st.caption("State/UT cyber-crime cases, growth, and rate per lakh (2018). Small aggregate dataset — analytics view, no ML.")

total_2018 = int(df["cases_2018"].sum())
total_2016 = int(df["cases_2016"].sum())
growth = ((total_2018 - total_2016) / total_2016) * 100 if total_2016 else 0
c1, c2, c3, c4 = st.columns(4)
c1.metric("States/UTs", f"{len(df)}")
c2.metric("Total cases (2018)", f"{total_2018:,}")
c3.metric("Total cases (2016)", f"{total_2016:,}")
c4.metric("Growth 2016→2018", f"{growth:.1f}%")

with st.sidebar:
    st.header("Filters")
    top_n = st.slider("Top N states", 5, len(df), 10)
    metric = st.selectbox("Rank by", ["cases_2018", "rate_per_lakh_2018", "change_2016_2018", "pct_change_2016_2018", "total_2016_2018"], index=0)
    states = st.multiselect("Focus states (optional)", options=sorted(df["state"]), default=[])

view = df.copy()
if states:
    view = view[view["state"].isin(states)]

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Trends", "Growth", "Data"])

with tab1:
    left, right = st.columns(2)
    rank = view.nlargest(top_n, metric).sort_values(metric, ascending=True)
    fig = px.bar(rank, x=metric, y="state", orientation="h", title=f"Top {min(top_n, len(rank))} by {metric}", text_auto=".2s")
    fig.update_layout(margin=dict(l=10,r=10,t=50,b=10), height=520)
    left.plotly_chart(fig, use_container_width=True)

    fig2 = px.scatter(view, x="population_lakhs_2018", y="cases_2018", size="rate_per_lakh_2018", hover_name="state",
                      title="Cases (2018) vs population (bubble = rate per lakh)", labels={"population_lakhs_2018":"Population (lakhs, 2018)", "cases_2018":"Cases (2018)"})
    fig2.update_layout(margin=dict(l=10,r=10,t=50,b=10), height=520)
    right.plotly_chart(fig2, use_container_width=True)

    st.subheader("Share of cases (2018)")
    share = view.nlargest(12, "share_2018_pct")[["state", "share_2018_pct"]]
    other = pd.DataFrame({"state": ["Other"], "share_2018_pct": [max(0, view["share_2018_pct"].sum() - share["share_2018_pct"].sum())]})
    share_plot = pd.concat([share, other], ignore_index=True)
    fig3 = px.pie(share_plot, names="state", values="share_2018_pct", hole=0.45)
    st.plotly_chart(fig3, use_container_width=True)

with tab2:
    st.subheader("2016–2018 trend (selected states)")
    trend_states = states if states else df.nlargest(top_n, "cases_2018")["state"].tolist()
    t = df[df["state"].isin(trend_states)].melt(id_vars=["state"], value_vars=["cases_2016","cases_2017","cases_2018"],
                                                var_name="year", value_name="cases")
    t["year"] = t["year"].str.replace("cases_", "", regex=False)
    fig4 = px.line(t, x="year", y="cases", color="state", markers=True, title="Cases by year")
    fig4.update_layout(margin=dict(l=10,r=10,t=50,b=10), height=560)
    st.plotly_chart(fig4, use_container_width=True)

with tab3:
    g = view.sort_values("change_2016_2018", ascending=False)
    fig5 = px.bar(g.head(top_n), x="change_2016_2018", y="state", orientation="h", title=f"Top {min(top_n,len(g))} absolute growth (2016→2018)")
    fig5.update_layout(margin=dict(l=10,r=10,t=50,b=10), height=520)
    st.plotly_chart(fig5, use_container_width=True)

    g2 = view.dropna(subset=["pct_change_2016_2018"]).sort_values("pct_change_2016_2018", ascending=False)
    fig6 = px.bar(g2.head(top_n), x="pct_change_2016_2018", y="state", orientation="h", title=f"Top {min(top_n,len(g2))} % growth (2016→2018)")
    fig6.update_layout(margin=dict(l=10,r=10,t=50,b=10), height=520)
    st.plotly_chart(fig6, use_container_width=True)

with tab4:
    st.dataframe(view.sort_values(metric, ascending=False), use_container_width=True)
    if metrics:
        st.subheader("Exported metrics")
        st.json(metrics)
    st.caption("Tip: compare absolute cases and rate-per-lakh together — large states dominate counts, smaller UTs can top rates.")
