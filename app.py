from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.anomaly import detect_anomalies
from src.data import get_series, load
from src.models import holt_winters, sarima_fit

st.set_page_config(page_title="Demand Forecasting", layout="wide")


@st.cache_data
def get_df():
    return load()


@st.cache_data
def forecasts(store, item, horizon):
    series = get_series(get_df(), store, item)
    fitted = sarima_fit(series)
    forecast = fitted.get_forecast(horizon)
    mean = forecast.predicted_mean.clip(lower=0)
    interval = forecast.conf_int().clip(lower=0)
    hw = pd.Series(holt_winters(series, horizon), index=mean.index)
    return mean, interval, hw


try:
    df = get_df()
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()

st.title("Retail Demand Forecasting & Anomaly Detection")
st.markdown(
    """
    <style>
    .navya-credit {
        position: fixed;
        right: 1rem;
        bottom: 1rem;
        z-index: 999999;
        padding: 0.45rem 0.8rem;
        border: 1px solid rgba(128, 128, 128, 0.35);
        border-radius: 999px;
        background: rgba(20, 23, 30, 0.92);
        color: #f3f4f6;
        font-size: 0.8rem;
        font-weight: 600;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.22);
        pointer-events: none;
    }
    </style>
    <div class="navya-credit">Made by NAVYA</div>
    """,
    unsafe_allow_html=True,
)
st.sidebar.header("Controls")
store = st.sidebar.selectbox("Store", sorted(df.store.unique()))
item = st.sidebar.selectbox("Item", sorted(df.item.unique()))
horizon = st.sidebar.slider("Forecast horizon (days)", 14, 90, 60)
threshold = st.sidebar.slider("Anomaly threshold (robust z)", 2.5, 6.0, 3.5)
series = get_series(df, int(store), int(item))

forecast_tab, anomaly_tab, leaderboard_tab = st.tabs(["Forecast", "Decomposition & anomalies", "Model leaderboard"])
with forecast_tab:
    mean, interval, hw = forecasts(int(store), int(item), horizon)
    history = series.iloc[-180:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history.index, y=history.values, name="History"))
    fig.add_trace(go.Scatter(x=list(mean.index) + list(mean.index[::-1]),
        y=list(interval.iloc[:, 1]) + list(interval.iloc[:, 0][::-1]), fill="toself",
        line={"width": 0}, opacity=0.22, name="SARIMA 95% interval"))
    fig.add_trace(go.Scatter(x=mean.index, y=mean.values, name="SARIMA"))
    fig.add_trace(go.Scatter(x=hw.index, y=hw.values, name="Holt-Winters"))
    fig.update_layout(yaxis_title="Daily sales", xaxis_title="Date")
    st.plotly_chart(fig, use_container_width=True)

with anomaly_tab:
    output = detect_anomalies(series, z=threshold)
    st.metric("Anomalies flagged", int(output.anomaly.sum()))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=output.index, y=output.sales, name="Sales"))
    flagged = output[output.anomaly]
    fig.add_trace(go.Scatter(x=flagged.index, y=flagged.sales, mode="markers",
        marker={"color": "red", "size": 8}, name="Anomaly"))
    st.plotly_chart(fig, use_container_width=True)
    st.line_chart(output[["trend", "seasonal"]])

with leaderboard_tab:
    path = Path("reports/leaderboard.csv")
    if path.exists():
        st.dataframe(pd.read_csv(path, index_col=0), use_container_width=True)
        st.caption("Mean across rolling-origin folds and sampled series. Lower is better; MASE below 1 beats seasonal naive.")
    else:
        st.info("Run `python -m src.backtest` to generate the model leaderboard.")
