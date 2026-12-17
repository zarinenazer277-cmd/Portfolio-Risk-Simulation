
import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title="Stock Price Simulation Model", page_icon="📈", layout="wide")
# Main title removed as requested.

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
      "Average ending position value":np.mean(e*shares),
      "95% VaR per share":start-np.percentile(e,5),
      "95% VaR for position":(start-np.percentile(e,5))*shares
    }

def path_chart(paths,start,title):
    fig=go.Figure()
    x=np.arange(paths.shape[1]+1)
    ids=np.linspace(0,len(paths)-1,min(len(paths),100),dtype=int)
    for i in ids:
        fig.add_trace(go.Scatter(
            x=x,y=np.r_[start,paths[i]],mode="lines",
            line=dict(color="rgba(112,183,200,.18)",width=1),
            showlegend=False,
            hovertemplate="Day %{x}<br>$%{y:,.2f}<extra></extra>"
        ))

    p5=np.r_[start,np.percentile(paths,5,axis=0)]
    p95=np.r_[start,np.percentile(paths,95,axis=0)]
    mean_path=np.r_[start,np.mean(paths,axis=0)]
    median_path=np.r_[start,np.median(paths,axis=0)]

    fig.add_trace(go.Scatter(x=x,y=p95,mode="lines",line=dict(width=0),
                             showlegend=False,hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=x,y=p5,mode="lines",line=dict(width=0),
        fill="tonexty",fillcolor="rgba(74,144,226,.20)",
        name="5th–95th percentile range",hoverinfo="skip"
    ))
    fig.add_trace(go.Scatter(
        x=x,y=mean_path,mode="lines",name="Mean path",
        line=dict(color="#F2C66D",width=3.5)
    ))
    fig.add_trace(go.Scatter(
        x=[x[-1]],y=[mean_path[-1]],mode="markers+text",
        text=[f"Mean: ${mean_path[-1]:,.2f}"],
        textposition="middle right",textfont=dict(color="#F2C66D",size=11),
        marker=dict(color="#F2C66D",size=6),
        showlegend=False,cliponaxis=False
    ))
    fig.add_trace(go.Scatter(
        x=x,y=median_path,mode="lines",name="Median path",
        line=dict(color="#9ED9F2",width=2.5,dash="dash")
    ))
    fig.add_trace(go.Scatter(
        x=[x[-1]],y=[median_path[-1]],mode="markers+text",
        text=[f"Median: ${median_path[-1]:,.2f}"],
        textposition="bottom right",textfont=dict(color="#9ED9F2",size=11),
        marker=dict(color="#9ED9F2",size=6),
        showlegend=False,cliponaxis=False
    ))
    fig.add_hline(y=start,line_dash="dot",line_color="rgba(230,238,245,.5)",
                  annotation_text="Starting price")
    fig.update_layout(
        title=title,xaxis_title="Trading days",yaxis_title="Stock price (USD)",
        template="plotly_dark",height=460,hovermode="x unified",
        legend=dict(orientation="h",yanchor="bottom",y=1.02,
                    xanchor="left",x=0,font=dict(size=11)),
        margin=dict(t=90,b=55,l=55,r=150)
    )
    fig.update_xaxes(showgrid=True,gridcolor="rgba(220,235,245,.12)")
    fig.update_yaxes(showgrid=True,gridcolor="rgba(220,235,245,.12)")
    return fig

def distribution_chart(paths,start,title):
    e=paths[:,-1]
    avg=float(np.mean(e))
    p5=float(np.percentile(e,5))

    # Use one shared set of bin edges for losses and profits.
    # Include the starting price as an exact edge so colours split cleanly.
    low=float(np.min(e))
    high=float(np.max(e))
    if np.isclose(low,high):
        low=min(low,start)-0.5
        high=max(high,start)+0.5
    base_edges=np.linspace(low,high,41)
    edges=np.unique(np.r_[base_edges,start])
    edges.sort()
    widths=np.diff(edges)
    centers=edges[:-1]+widths/2

    loss_counts,_=np.histogram(e[e<start],bins=edges)
    profit_counts,_=np.histogram(e[e>=start],bins=edges)

    fig=go.Figure()
    fig.add_trace(go.Bar(
        x=centers,y=loss_counts,width=widths*0.96,
        name="Ending price below start (loss)",
        marker=dict(color="#E06B6B",
                    line=dict(color="rgba(245,248,250,.45)",width=.5))
    ))
    fig.add_trace(go.Bar(
        x=centers,y=profit_counts,width=widths*0.96,
        name="Ending price at/above start (profit)",
        marker=dict(color="#55B985",
                    line=dict(color="rgba(245,248,250,.45)",width=.5))
    ))

    fig.add_vline(x=p5,line_dash="dash",line_color="#F07171",line_width=2)
    fig.add_vline(x=avg,line_dash="solid",line_color="#FFFFFF",line_width=2.5)

    # Separate label rows above the plotting area to prevent collisions.
    fig.add_annotation(
        x=p5,y=1.04,xref="x",yref="paper",
        text=f"5th percentile: ${p5:,.2f}",showarrow=False,
        xanchor="left",yanchor="bottom",xshift=7,
        font=dict(color="#F07171",size=11),
        bgcolor="rgba(20,43,74,.92)",borderpad=3
    )
    fig.add_annotation(
        x=avg,y=1.13,xref="x",yref="paper",
        text=f"Mean: ${avg:,.2f}",showarrow=False,
        xanchor="right",yanchor="bottom",xshift=-7,
        font=dict(color="#FFFFFF",size=11),
        bgcolor="rgba(20,43,74,.92)",borderpad=3
    )
    fig.update_layout(
        title=title,xaxis_title="Ending stock price (USD)",
        yaxis_title="Number of simulations",template="plotly_dark",
        height=450,bargap=0,barmode="overlay",
        legend=dict(orientation="h",yanchor="top",y=-0.18,
                    xanchor="left",x=0,font=dict(size=10)),
        margin=dict(t=125,b=90,l=55,r=35)
    )
    fig.update_xaxes(showgrid=True,gridcolor="rgba(220,235,245,.12)")
    fig.update_yaxes(showgrid=True,gridcolor="rgba(220,235,245,.12)",
                     rangemode="tozero")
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
        st.write(f"95% VaR per share: **${s['95% VaR per share']:,.2f}**")
        st.write(f"95% VaR for {item['shares']} shares: **${s['95% VaR for position']:,.2f}**")
        st.caption("95% VaR = starting price minus the 5th-percentile ending price. A negative value means the 5th-percentile outcome is still above the starting price.")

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

st.markdown("## Stock Price Simulation Workspace")
st.caption("Configure your inputs, explore each simulation method, and compare their results.")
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
        st.caption(
            "Compare the three simulated price paths. Each method's key results "
            "are displayed directly below its graph."
        )

        method_names = [
            "Historical Simulation",
            "Bootstrap Simulation",
            "Monte Carlo Simulation",
        ]
        for name in method_names:
            item = res[name]
            s = item["stats"]
            st.markdown(f"### {name}")
            st.plotly_chart(
                path_chart(item["paths"], item["start"], f"{name}: Simulated stock-price paths"),
                use_container_width=True,
                key=f"comparison_path_{name}"
            )
            metric_cols = st.columns(4)
            metric_cols[0].metric("Expected ending price", f"${s['Average ending price']:,.2f}")
            metric_cols[1].metric("Expected return", f"{s['Expected return']:.2%}")
            metric_cols[2].metric("Probability of loss", f"{s['Probability of loss']:.1%}")
            metric_cols[3].metric("95% VaR (per share)", f"${s['95% VaR per share']:,.2f}")
            if item["possible"] is not None and item["actual"] < item["requested"]:
                st.caption(
                    f"Historical windows available: {item['possible']:,}; "
                    f"paths used: {item['actual']:,}."
                )
            st.divider()

    with st.expander("Download simulation paths"):
        for name,item in res.items():
            frame=pd.DataFrame(
                item["paths"],
                columns=[f"Day_{i}" for i in range(1,item["paths"].shape[1]+1)]
            )
            st.download_button(
                f"Download {name} paths (CSV)",
                frame.to_csv(index=False).encode(),
                file_name=f"{st.session_state.ticker_used}_{name.lower().replace(' ','_')}.csv",
                mime="text/csv",
                key=f"dl_{name}"
            )
else:
    for tab in [th,tb,tm,tc]:
        with tab: st.info("Run all simulations from the sidebar to view this section.")

st.divider()
st.caption("Educational model only—not a forecast or guarantee. Monte Carlo assumes normally distributed daily log returns. Historical patterns and model assumptions may not represent future market behaviour.")
