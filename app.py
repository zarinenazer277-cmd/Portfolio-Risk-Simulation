
import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title="Stock Price Simulation Model", page_icon="📈", layout="wide")
st.title("📈 Stock Price Simulation Model")
st.caption("Compare Historical, Bootstrap and Monte Carlo stock-price simulations.")

DEFAULTS = {"ticker":"AAPL","start_price":200.0,"shares":10,"horizon":252,"simulations":1000,"period":"5y","seed":42}
for k,v in DEFAULTS.items():
    if k not in st.session_state: st.session_state[k] = v
if "results" not in st.session_state: st.session_state.results = None

st.markdown("""<style>
.block-container{padding-top:1.5rem}
div[data-testid="stMetric"]{background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.13);padding:12px 15px;border-radius:12px}
div[data-testid="stMetricLabel"]{color:#B9C9D9}
div[data-testid="stMetricValue"]{color:#F4F7FA}
</style>""", unsafe_allow_html=True)

def get_returns(ticker, period):
    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    if df.empty: raise ValueError("No data found. Check the ticker and try again.")
    close = df["Close"]
    if isinstance(close, pd.DataFrame): close = close.iloc[:,0]
    close = close.dropna().astype(float)
    r = close.pct_change().dropna().to_numpy()
    if len(r) < 30: raise ValueError("Not enough history. Select a longer data period.")
    return close, r

def simulate(method, start, r, horizon, n, rng):
    if method == "Historical Simulation":
        possible = len(r)-horizon+1
        if possible < 1: raise ValueError("Horizon exceeds the available historical return history.")
        count = min(n, possible)
        starts = np.linspace(0, possible-1, count, dtype=int)
        sampled = np.vstack([r[s:s+horizon] for s in starts])
        return start*np.cumprod(1+sampled,axis=1), count, possible
    if method == "Bootstrap Simulation":
        sampled = rng.choice(r,size=(n,horizon),replace=True)
        return start*np.cumprod(1+sampled,axis=1), n, None
    lr = np.log1p(r)
    generated = rng.normal(np.mean(lr),np.std(lr,ddof=1),size=(n,horizon))
    return start*np.exp(np.cumsum(generated,axis=1)), n, None

def stats(paths,start,shares):
    e=paths[:,-1]
    return {
      "Number of simulations":len(e),
      "Average ending price":np.mean(e),
      "Median ending price":np.median(e),
      "Minimum ending price":np.min(e),
      "Maximum ending price":np.max(e),
      "Probability of loss":np.mean(e<start),
      "5th percentile":np.percentile(e,5),
      "95th percentile":np.percentile(e,95),
      "Expected return":np.mean(e/start-1),
      "Probability of profit":np.mean(e>start),
      "Average ending position value":np.mean(e*shares)
    }

def path_chart(paths,start,title):
    fig=go.Figure()
    x=np.arange(paths.shape[1]+1)
    ids=np.linspace(0,len(paths)-1,min(len(paths),100),dtype=int)
    for i in ids:
        fig.add_trace(go.Scatter(x=x,y=np.r_[start,paths[i]],mode="lines",
          line=dict(color="rgba(112,183,200,.23)",width=1),showlegend=False,
          hovertemplate="Day %{x}<br>$%{y:,.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=x,y=np.r_[start,np.mean(paths,axis=0)],mode="lines",
      name="Average path",line=dict(color="#F2C66D",width=3.5)))
    fig.add_hline(y=start,line_dash="dot",line_color="rgba(230,238,245,.5)",
                  annotation_text="Starting price")
    fig.update_layout(title=title,xaxis_title="Trading days",yaxis_title="Stock price (USD)",
      template="plotly_dark",height=460,hovermode="x unified")
    fig.update_xaxes(showgrid=True,gridcolor="rgba(220,235,245,.12)")
    fig.update_yaxes(showgrid=True,gridcolor="rgba(220,235,245,.12)")
    return fig

def distribution_chart(paths,start,title):
    e=paths[:,-1]; avg=np.mean(e); med=np.median(e); p5,p95=np.percentile(e,[5,95])
    fig=go.Figure(go.Histogram(x=e,nbinsx=40,name="Ending prices",
      marker=dict(color="#70B7C8",line=dict(color="rgba(245,248,250,.5)",width=.7))))
    fig.add_vline(x=start,line_dash="dash",line_color="#F2C66D",annotation_text="Starting price")
    fig.add_vline(x=avg,line_color="#F7F7F7",line_width=2,annotation_text="Average")
    fig.add_vline(x=med,line_dash="dot",line_color="#A9D7B8",line_width=2,annotation_text="Median")
    fig.add_vrect(x0=p5,x1=p95,fillcolor="rgba(112,183,200,.10)",line_width=0)
    fig.update_layout(title=title,xaxis_title="Ending stock price (USD)",
      yaxis_title="Number of simulations",template="plotly_dark",height=390,bargap=.04)
    fig.update_xaxes(showgrid=True,gridcolor="rgba(220,235,245,.12)")
    fig.update_yaxes(showgrid=True,gridcolor="rgba(220,235,245,.12)")
    return fig

def show_method(name,item):
    p=item["paths"]; s=item["stats"]
    st.subheader(name)
    if item["possible"] is not None and item["actual"] < item["requested"]:
        st.info(f"{item['possible']:,} consecutive historical windows are available for this horizon. Used {item['actual']:,} paths (rather than {item['requested']:,} requested).")
    st.plotly_chart(path_chart(p,item["start"],name+": Simulated stock-price paths"),use_container_width=True)
    st.plotly_chart(distribution_chart(p,item["start"],name+": Ending stock-price distribution"),use_container_width=True)
    labels=[("Number simulated",f"{s['Number of simulations']:,}"),
      ("Average ending price",f"${s['Average ending price']:,.2f}"),
      ("Median ending price",f"${s['Median ending price']:,.2f}"),
      ("Probability of loss",f"{s['Probability of loss']:.1%}"),
      ("Minimum ending price",f"${s['Minimum ending price']:,.2f}"),
      ("Maximum ending price",f"${s['Maximum ending price']:,.2f}"),
      ("5th percentile",f"${s['5th percentile']:,.2f}"),
      ("95th percentile",f"${s['95th percentile']:,.2f}")]
    cols=st.columns(4)
    for i,(label,value) in enumerate(labels):
        cols[i%4].metric(label,value)
    with st.expander("Additional statistics"):
        st.write(f"Expected return: **{s['Expected return']:.2%}**")
        st.write(f"Probability of profit: **{s['Probability of profit']:.2%}**")
        st.write(f"Average ending value of {item['shares']} shares: **${s['Average ending position value']:,.2f}**")

with st.sidebar:
    st.header("Inputs & Settings")
    st.text_input("Stock ticker",key="ticker",help="Examples: AAPL, MSFT, TSLA, NVDA")
    st.number_input("Starting stock price (USD)",min_value=.01,step=1.0,key="start_price")
    st.number_input("Number of shares",min_value=1,step=1,key="shares")
    st.number_input("Investment horizon (trading days)",min_value=1,max_value=1260,key="horizon")
    st.number_input("Number of simulations",min_value=10,max_value=20000,step=100,key="simulations")
    st.selectbox("Historical data period",["1y","2y","5y","10y","max"],key="period",index=2)
    st.number_input("Random seed",min_value=0,max_value=999999,key="seed")
    run=st.button("▶ Run all simulations",type="primary",use_container_width=True)
    reset=st.button("↺ Reset all",use_container_width=True)
    st.caption("Historical market data is downloaded automatically. Your entered starting price is the common starting point for every path.")

if reset:
    for k in list(st.session_state.keys()):
        if k not in DEFAULTS: del st.session_state[k]
    for k,v in DEFAULTS.items(): st.session_state[k]=v
    st.session_state.results=None
    st.rerun()

t0,th,tb,tm,tc=st.tabs(["Inputs & Settings","Historical Simulation","Bootstrap Simulation","Monte Carlo Simulation","Side-by-Side Comparison"])
with t0:
    st.subheader("How the model works")
    st.write("All methods use the same ticker's actual historical daily returns and your manually entered starting price.")
    st.markdown("""
    - **Historical Simulation:** replays consecutive windows of actual historical daily returns.
    - **Bootstrap Simulation:** randomly samples historical daily returns with replacement.
    - **Monte Carlo Simulation:** generates new daily log returns using a normal distribution estimated from historical data.

    Each method has a stock-price paths graph, an ending stock-price distribution graph, and summary statistics.
    """)
    if st.session_state.results is None: st.info("Enter your settings in the sidebar, then click **Run all simulations**.")
    else: st.success("Simulation results are ready. Open the other tabs to explore them.")

if run:
    ticker=st.session_state.ticker.strip().upper()
    try:
        with st.spinner(f"Downloading {ticker} history and running all simulations..."):
            prices,r=get_returns(ticker,st.session_state.period)
            out={}
            for j,name in enumerate(["Historical Simulation","Bootstrap Simulation","Monte Carlo Simulation"]):
                paths,actual,possible=simulate(name,float(st.session_state.start_price),r,
                  int(st.session_state.horizon),int(st.session_state.simulations),
                  np.random.default_rng(int(st.session_state.seed)+j))
                out[name]={"paths":paths,"stats":stats(paths,float(st.session_state.start_price),int(st.session_state.shares)),
                  "actual":actual,"possible":possible,"requested":int(st.session_state.simulations),
                  "start":float(st.session_state.start_price),"shares":int(st.session_state.shares)}
            st.session_state.results=out
            st.session_state.ticker_used=ticker
        st.success("All three simulations completed.")
    except Exception as e:
        st.error(f"Could not run simulations: {e}")

res=st.session_state.results
if res:
    with th: show_method("Historical Simulation",res["Historical Simulation"])
    with tb: show_method("Bootstrap Simulation",res["Bootstrap Simulation"])
    with tm: show_method("Monte Carlo Simulation",res["Monte Carlo Simulation"])
    with tc:
        st.subheader("Side-by-side comparison")
        df=pd.DataFrame({k:v["stats"] for k,v in res.items()}).T
        shown=df.copy()
        for c in ["Average ending price","Median ending price","Minimum ending price","Maximum ending price","5th percentile","95th percentile","Average ending position value"]:
            shown[c]=shown[c].map(lambda x:f"${x:,.2f}")
        for c in ["Probability of loss","Probability of profit","Expected return"]:
            shown[c]=shown[c].map(lambda x:f"{x:.2%}")
        st.dataframe(shown,use_container_width=True)
        metric=st.selectbox("Compare a metric",["Average ending price","Median ending price","5th percentile","95th percentile","Probability of loss","Expected return"])
        chart=pd.DataFrame({"Method":list(res.keys()),metric:[v["stats"][metric] for v in res.values()]})
        fig=px.bar(chart,x="Method",y=metric,color="Method",template="plotly_dark",title=f"Method comparison: {metric}")
        fig.update_layout(showlegend=False,height=380)
        st.plotly_chart(fig,use_container_width=True)
        st.download_button("Download comparison table (CSV)",df.to_csv().encode(),file_name=f"{st.session_state.ticker_used}_comparison.csv",mime="text/csv")
        with st.expander("Download simulation paths"):
            for name,item in res.items():
                frame=pd.DataFrame(item["paths"],columns=[f"Day_{i}" for i in range(1,item["paths"].shape[1]+1)])
                st.download_button(f"Download {name} paths (CSV)",frame.to_csv(index=False).encode(),
                  file_name=f"{st.session_state.ticker_used}_{name.lower().replace(' ','_')}.csv",
                  mime="text/csv",key=f"dl_{name}")
else:
    for tab in [th,tb,tm,tc]:
        with tab: st.info("Run all simulations from the sidebar to view this section.")

st.divider()
st.caption("Educational model only—not a forecast or guarantee. Monte Carlo assumes normally distributed daily log returns. Historical patterns and model assumptions may not represent future market behaviour.")
