import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import plotly.express as px
from datetime import date

st.set_page_config(
    page_title="Portfolio Risk Lab",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

ASSETS = ["Stocks", "Bonds", "Cryptocurrencies", "Gold"]
TICKERS = {"Stocks": "SPY", "Bonds": "AGG", "Cryptocurrencies": "BTC-USD", "Gold": "GLD"}
ANNUAL_MEANS = np.array([0.08, 0.035, 0.15, 0.05])
ANNUAL_VOLS = np.array([0.18, 0.06, 0.65, 0.15])
CORR = np.array([
    [1.00, 0.10, 0.25, 0.05],
    [0.10, 1.00, 0.00, 0.20],
    [0.25, 0.00, 1.00, 0.00],
    [0.05, 0.20, 0.00, 1.00],
])

st.markdown("""
<style>
    :root {
        --navy: #142B4A;
        --teal: #287C87;
        --gold: #D5A642;
        --pale: #E8EEF4;
    }
    .block-container {padding-top: 2rem; padding-bottom: 3rem;}
    h1, h2, h3 {color: var(--navy);}
    div[data-testid="stMetric"] {
        background: #E8EEF4;
        border: 1px solid #CAD6E2;
        padding: 14px 16px;
        border-radius: 12px;
    }
    div[data-testid="stMetric"] label {color: #287C87 !important;}
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #142B4A !important;
        font-weight: 750 !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricDelta"] {
        color: #142B4A !important;
    }
    .intro-card {
        padding: 1rem 1.2rem;
        border: 1px solid #CAD6E2;
        border-left: 5px solid #287C87;
        border-radius: 14px;
        background: #F4F7FA;
        color: #142B4A;
        margin-bottom: 1rem;
    }
    div.stButton > button[kind="primary"] {
        background: #142B4A;
        border: 1px solid #142B4A;
        color: white;
        border-radius: 9px;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #287C87;
        border-color: #287C87;
        color: white;
    }
    div[data-baseweb="tab-list"] button[aria-selected="true"] {
        color: #142B4A;
        border-bottom-color: #D5A642;
    }
    section[data-testid="stSidebar"] {
        border-right: 1px solid #CAD6E2;
    }
</style>
""", unsafe_allow_html=True)

st.title("📈 Portfolio Risk Simulation")
st.markdown(
    '<div class="intro-card">Compare three quantitative risk-modelling approaches — '
    '<b>Historical Simulation</b>, <b>Bootstrap Resampling</b>, and '
    '<b>Monte Carlo Simulation</b> — across a portfolio of four asset classes.</div>',
    unsafe_allow_html=True
)

@st.cache_data(show_spinner=False)
def get_historical_returns(start_date):
    prices = yf.download(list(TICKERS.values()), start=start_date, auto_adjust=True, progress=False)
    if prices.empty:
        raise ValueError("No market data was returned. Please try a later start date.")
    if isinstance(prices.columns, pd.MultiIndex):
        prices = prices["Close"]
    else:
        prices = prices.rename(columns={v: k for k, v in TICKERS.items()})
    prices = prices.rename(columns={v: k for k, v in TICKERS.items()})
    prices = prices.reindex(columns=ASSETS)
    returns = prices.pct_change().dropna().dropna(axis=1)
    if len(returns.columns) != len(ASSETS):
        raise ValueError("Some market data could not be downloaded. Please try again later.")
    return returns

def get_hypothetical_returns(n_days=1500, seed=42):
    rng = np.random.default_rng(seed)
    daily_means = ANNUAL_MEANS / 252
    daily_vols = ANNUAL_VOLS / np.sqrt(252)
    cov = np.outer(daily_vols, daily_vols) * CORR
    data = rng.multivariate_normal(daily_means, cov, size=n_days)
    return pd.DataFrame(data, columns=ASSETS)

def risk_metrics(portfolio_returns, confidence):
    losses = -np.asarray(portfolio_returns)
    var = np.quantile(losses, confidence)
    es = losses[losses >= var].mean()
    return {
        "VaR": var,
        "Expected Shortfall": es,
        "Mean Daily Return": np.mean(portfolio_returns),
        "Daily Volatility": np.std(portfolio_returns, ddof=1),
    }

def simulate_all(data, weights, confidence, n_sims, seed=7):
    rng = np.random.default_rng(seed)
    matrix = data[ASSETS].to_numpy()
    historical_portfolio = matrix @ weights
    hist_sample = rng.choice(historical_portfolio, size=n_sims, replace=True)
    row_indices = rng.integers(0, len(matrix), size=n_sims)
    bootstrap_sample = matrix[row_indices] @ weights
    mean = matrix.mean(axis=0)
    cov = np.cov(matrix, rowvar=False)
    monte_carlo = rng.multivariate_normal(mean, cov, size=n_sims) @ weights
    outputs = {
        "Historical Simulation": hist_sample,
        "Bootstrap Resampling": bootstrap_sample,
        "Monte Carlo Simulation": monte_carlo,
    }
    rows = []
    for method, values in outputs.items():
        rows.append({"Method": method, **risk_metrics(values, confidence)})
    return pd.DataFrame(rows), outputs

with st.sidebar:
    st.header("⚙️ Simulation controls")
    st.caption("Adjust the portfolio and model settings below.")
    raw_weights = []
    defaults = [40, 30, 20, 10]
    for asset, default in zip(ASSETS, defaults):
        raw_weights.append(st.slider(f"{asset} (%)", 0, 100, default, 1))
    weights = np.array(raw_weights, dtype=float)
    if weights.sum() == 0:
        weights = np.array(defaults, dtype=float)
    weights = weights / weights.sum()
    st.caption("Weights are automatically normalized to 100%.")
    st.divider()
    data_choice = st.selectbox("Data source", ["Both", "Historical", "Hypothetical"])
    confidence_pct = st.selectbox("Confidence level", [95, 99], index=0)
    n_sims = st.select_slider("Number of scenarios", options=[1000, 5000, 10000, 25000, 50000], value=10000)
    start_date = st.date_input("Historical data start date", value=date(2018, 1, 1), max_value=date.today())
    run = st.button("▶ Run simulation", type="primary", use_container_width=True)
    st.caption("Historical data requires an internet connection.")

left, right = st.columns([1, 1.5], gap="large")
with left:
    st.subheader("Portfolio allocation")
    allocation = pd.DataFrame({"Asset": ASSETS, "Weight": weights})
    allocation_fig = px.pie(
        allocation, names="Asset", values="Weight", hole=0.58,
        color_discrete_sequence=["#142B4A", "#287C87", "#D5A642", "#8FA6B8"]
    )
    allocation_fig.update_layout(
        margin=dict(t=10, b=10, l=10, r=10),
        legend_title_text="Asset class",
        height=330
    )
    st.plotly_chart(allocation_fig, use_container_width=True)
with right:
    st.subheader("Current portfolio weights")
    weight_cols = st.columns(4)
    for col, asset, weight in zip(weight_cols, ASSETS, weights):
        with col:
            st.metric(asset, f"{weight:.1%}")
    st.markdown("**Model settings**")
    st.write(
        f"- Data source: **{data_choice}**  \n"
        f"- Confidence level: **{confidence_pct}%**  \n"
        f"- Simulation scenarios: **{n_sims:,}**"
    )

if run or "simulation_results" not in st.session_state:
    st.session_state["simulation_results"] = {}
    with st.spinner("Preparing data and running the simulations..."):
        try:
            datasets = {}
            if data_choice in ["Both", "Historical"]:
                datasets["Historical data"] = get_historical_returns(start_date.isoformat())
            if data_choice in ["Both", "Hypothetical"]:
                datasets["Hypothetical data"] = get_hypothetical_returns()
            for label, dataset in datasets.items():
                results, distributions = simulate_all(dataset, weights, confidence_pct / 100, n_sims)
                st.session_state["simulation_results"][label] = (results, distributions, dataset)
            st.session_state["run_settings"] = {
                "data_choice": data_choice, "confidence_pct": confidence_pct, "n_sims": n_sims
            }
        except Exception as exc:
            st.error(f"Could not complete the simulation: {exc}")
            st.stop()

results_store = st.session_state.get("simulation_results", {})
if results_store:
    st.divider()
    st.header("Simulation results")
    st.caption("Each method has its own distribution chart below, so you can examine the three models separately.")

    for label, (results, distributions, dataset) in results_store.items():
        st.subheader(label)
        st.caption(f"{len(dataset):,} daily observations in the source dataset")
        formatted = results.copy()
        for col in ["VaR", "Expected Shortfall", "Mean Daily Return", "Daily Volatility"]:
            formatted[col] = formatted[col].map(lambda x: f"{x:.4%}")
        st.dataframe(formatted, use_container_width=True, hide_index=True)

        tabs = st.tabs(["Historical Simulation", "Bootstrap Resampling", "Monte Carlo Simulation"])
        method_colors = {
            "Historical Simulation": "#142B4A",
            "Bootstrap Resampling": "#287C87",
            "Monte Carlo Simulation": "#D5A642",
        }
        for tab, (method, values) in zip(tabs, distributions.items()):
            with tab:
                chart_data = pd.DataFrame({"Portfolio daily return": values})
                fig = px.histogram(
                    chart_data, x="Portfolio daily return", nbins=65,
                    title=f"{method} — {label}",
                    labels={"Portfolio daily return": "Simulated daily portfolio return"},
                    color_discrete_sequence=[method_colors[method]]
                )
                fig.update_layout(
                    showlegend=False,
                    margin=dict(t=55, b=20, l=20, r=20),
                    height=390
                )
                fig.update_xaxes(tickformat=".1%")
                st.plotly_chart(fig, use_container_width=True)
                st.caption(f"Scenarios: {len(values):,} | Confidence level: {confidence_pct}%")

        with st.expander(f"Export {label} data"):
            st.download_button(
                f"Download {label} risk results (CSV)",
                results.to_csv(index=False).encode("utf-8"),
                file_name=f"{label.lower().replace(' ', '_')}_risk_results.csv",
                mime="text/csv",
                key=f"{label}_results_download"
            )
            st.download_button(
                f"Download {label} daily returns (CSV)",
                dataset.to_csv(index=True).encode("utf-8"),
                file_name=f"{label.lower().replace(' ', '_')}_daily_returns.csv",
                mime="text/csv",
                key=f"{label}_returns_download"
            )

with st.expander("📘 Methodology and model limitations"):
    st.markdown("""
    **Historical Simulation:** samples observed portfolio daily returns to estimate a loss distribution.

    **Bootstrap Resampling:** resamples complete rows of asset returns with replacement, preserving same-day cross-asset relationships.

    **Monte Carlo Simulation:** generates multivariate-normal return scenarios using the sample mean and covariance matrix.

    **Value at Risk (VaR):** the loss threshold at the selected confidence level.

    **Expected Shortfall:** the average loss among scenarios at or beyond VaR.

    **Limitations:** Historical prices use ETFs as proxies for broad asset classes. Hypothetical data are synthetic assumptions, not forecasts. The model is a one-period risk illustration; it does not account for changing portfolio weights, transaction costs, taxes, or all real-world market dynamics. Monte Carlo results depend on the multivariate-normal assumption.
    """)
