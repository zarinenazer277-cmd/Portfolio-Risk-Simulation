# Stock Price Simulation Model

Educational Streamlit application comparing Historical, Bootstrap, and Monte Carlo stock-price simulations.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

The app downloads adjusted historical prices, derives daily returns, and applies each simulation method. Historical Simulation replays consecutive historical return windows; Bootstrap samples historical daily returns with replacement; Monte Carlo generates normally distributed daily log returns using historical estimates.

This is an educational model, not an investment forecast or guarantee. Monte Carlo assumes normally distributed daily log returns. Historical patterns and model assumptions may not represent future market behaviour.
