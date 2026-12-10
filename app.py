import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import plotly.express as px
from datetime import date

st.set_page_config(page_title="Portfolio Risk Simulation", page_icon="📊", layout="wide")
st.title("📊 Portfolio Risk Simulation")
st.caption("Compare Historical Simulation, Bootstrap Resampling, and Monte Carlo Simulation.")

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
        metrics = risk_metrics(values, confidence)
        rows.append({"Method": method, **metrics})
    return pd.DataFrame(rows), outputs

with st.sidebar:
    st.header("Simulation settings")
    st.write("Set portfolio weights. They will be automatically normalized to 100%.")
    raw_weights = []
    defaults = [40, 30, 20, 10]
    for asset, default in zip(ASSETS, defaults):
        raw_weights.append(st.slider(f"{asset} (%)", 0, 100, default, 1))
    weights = np.array(raw_weights, dtype=float)
    if weights.sum() == 0:
        weights = np.array(defaults, dtype=float)
    weights = weights / weights.sum()
    st.caption("Normalized weights: " + " | ".join(f"{a}: {w:.1%}" for a, w in zip(ASSETS, weights)))

    data_choice = st.selectbox("Dataset", ["Both", "Historical", "Hypothetical"])
    confidence_pct = st.selectbox("Confidence level", [95, 99], index=0)
    n_sims = st.select_slider("Number of scenarios", options=[1000, 5000, 10000, 25000, 50000], value=10000)
    start_date = st.date_input("Historical data start date", value=date(2018, 1, 1), max_value=date.today())
    run = st.button("▶ Run simulation", type="primary", use_container_width=True)

st.subheader("Portfolio allocation")
allocation = pd.DataFrame({"Asset": ASSETS, "Weight": weights})
st.plotly_chart(px.pie(allocation, names="Asset", values="Weight", hole=0.4), use_container_width=True)

if run or "simulation_results" not in st.session_state:
    st.session_state["simulation_results"] = {}
    with st.spinner("Preparing data and running simulations..."):
        try:
            datasets = {}
            if data_choice in ["Both", "Historical"]:
                datasets["Historical data"] = get_historical_returns(start_date.isoformat())
            if data_choice in ["Both", "Hypothetical"]:
                datasets["Hypothetical data"] = get_hypothetical_returns()
            for label, dataset in datasets.items():
                results, distributions = simulate_all(dataset, weights, confidence_pct / 100, n_sims)
                st.session_state["simulation_results"][label] = (results, distributions, dataset)
        except Exception as exc:
            st.error(f"Could not complete the simulation: {exc}")
            st.stop()

results_store = st.session_state.get("simulation_results", {})
if results_store:
    for label, (results, distributions, dataset) in results_store.items():
        st.divider()
        st.header(label)
        st.caption(f"{len(dataset):,} daily observations | {n_sims:,} simulated scenarios | {confidence_pct}% confidence")
        display = results.copy()
        for col in ["VaR", "Expected Shortfall", "Mean Daily Return", "Daily Volatility"]:
            display[col] = display[col].map(lambda x: f"{x:.4%}")
        st.dataframe(display, use_container_width=True, hide_index=True)
        chart_df = pd.DataFrame({
            "Portfolio daily return": np.concatenate(list(distributions.values())),
            "Method": np.repeat(list(distributions.keys()), [len(v) for v in distributions.values()])
        })
        fig = px.histogram(chart_df, x="Portfolio daily return", color="Method", barmode="overlay",
                           opacity=0.6, nbins=70, title=f"Simulated portfolio return distributions — {label}")
        fig.update_xaxes(tickformat=".1%")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button(
            f"Download {label} risk results (CSV)",
            results.to_csv(index=False).encode("utf-8"),
            file_name=f"{label.lower().replace(' ', '_')}_risk_results.csv",
            mime="text/csv"
        )
        st.download_button(
            f"Download {label} daily returns (CSV)",
            dataset.to_csv(index=True).encode("utf-8"),
            file_name=f"{label.lower().replace(' ', '_')}_daily_returns.csv",
            mime="text/csv"
        )

with st.expander("Methodology and limitations"):
    st.markdown("""
    - **Historical Simulation:** resamples observed portfolio daily returns to estimate a loss distribution.
    - **Bootstrap Resampling:** resamples complete rows of asset returns with replacement, preserving same-day cross-asset relationships.
    - **Monte Carlo Simulation:** generates multivariate-normal return scenarios using the sample mean and covariance matrix.
    - **Value at Risk (VaR):** loss threshold at the selected confidence level.
    - **Expected Shortfall:** average loss among scenarios at or beyond VaR.

    **Important limitations:** Historical prices use ETFs as proxies for broad asset classes. Hypothetical data are synthetic assumptions, not forecasts. The model is a one-period risk illustration; it does not account for changing portfolio weights, transaction costs, taxes, or all real-world market dynamics. Monte Carlo results depend on the multivariate-normal assumption.
    """)
