import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from data.synthetic import get_synthetic_orderbook
from utils.ofi import calculate_ofi, ml_predict, simulate_order_book

try:
    import sklearn  # noqa: F401
except ImportError:
    import subprocess

    subprocess.check_call([sys.executable, "-m", "pip", "install", "scikit-learn"])
    import sklearn  # noqa: F401

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="#94a3b8", size=12),
    margin=dict(l=8, r=8, t=36, b=8),
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse 80% 50% at 20% -10%, rgba(0, 245, 212, 0.12), transparent 55%),
        radial-gradient(ellipse 60% 40% at 90% 10%, rgba(247, 37, 133, 0.10), transparent 50%),
        radial-gradient(ellipse 50% 30% at 50% 100%, rgba(255, 214, 10, 0.06), transparent 45%),
        linear-gradient(165deg, #050810 0%, #0b1120 45%, #0f172a 100%);
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

.hero {
    padding: 1.75rem 2rem;
    border-radius: 20px;
    border: 1px solid rgba(0, 245, 212, 0.18);
    background: linear-gradient(135deg, rgba(255,255,255,0.06) 0%, rgba(255,255,255,0.02) 100%);
    backdrop-filter: blur(16px);
    box-shadow: 0 24px 48px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255,255,255,0.08);
    margin-bottom: 1.25rem;
}

.hero h1 {
    margin: 0 0 0.35rem 0;
    font-size: 2.1rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    background: linear-gradient(90deg, #ffffff 0%, #00f5d4 55%, #7dd3fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    margin: 0;
    color: #94a3b8;
    font-size: 1rem;
}

.badges {
    display: flex;
    gap: 0.55rem;
    flex-wrap: wrap;
    margin-top: 1rem;
}

.badge {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 0.35rem 0.75rem;
    border-radius: 999px;
    border: 1px solid rgba(255,255,255,0.12);
}

.badge-live {
    color: #34d399;
    border-color: rgba(52, 211, 153, 0.35);
    background: rgba(52, 211, 153, 0.12);
    box-shadow: 0 0 18px rgba(52, 211, 153, 0.25);
}

.badge-synth {
    color: #fcd34d;
    border-color: rgba(252, 211, 77, 0.35);
    background: rgba(252, 211, 77, 0.10);
}

.badge-ml {
    color: #67e8f9;
    border-color: rgba(103, 232, 249, 0.35);
    background: rgba(103, 232, 249, 0.10);
}

.glass-card {
    padding: 1.1rem 1.25rem;
    border-radius: 16px;
    border: 1px solid rgba(255,255,255,0.08);
    background: linear-gradient(160deg, rgba(255,255,255,0.05) 0%, rgba(255,255,255,0.02) 100%);
    backdrop-filter: blur(12px);
    box-shadow: 0 12px 32px rgba(0,0,0,0.25);
    height: 100%;
}

.card-label {
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 0.35rem;
}

.card-value {
    font-size: 1.65rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #f8fafc;
    font-family: 'JetBrains Mono', monospace;
}

.card-delta-up { color: #34d399; font-size: 0.85rem; font-weight: 600; }
.card-delta-down { color: #fb7185; font-size: 0.85rem; font-weight: 600; }
.card-delta-neutral { color: #94a3b8; font-size: 0.85rem; font-weight: 600; }

.panel-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #e2e8f0;
    margin: 0 0 0.75rem 0;
    letter-spacing: 0.02em;
}

.panel-wrap {
    padding: 1rem 1.1rem 0.4rem 1.1rem;
    border-radius: 18px;
    border: 1px solid rgba(255,255,255,0.07);
    background: rgba(15, 23, 42, 0.55);
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.04);
}

.signal-box {
    text-align: center;
    padding: 1.25rem 1rem;
    border-radius: 16px;
    border: 1px solid rgba(255,255,255,0.08);
    background: linear-gradient(180deg, rgba(255,255,255,0.04) 0%, rgba(255,255,255,0.01) 100%);
    margin-bottom: 0.85rem;
}

.signal-icon {
    font-size: 2.6rem;
    line-height: 1;
    margin-bottom: 0.35rem;
}

.signal-label {
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #64748b;
}

.signal-action {
    font-size: 1.35rem;
    font-weight: 800;
    margin-top: 0.25rem;
}

.signal-bull { color: #34d399; text-shadow: 0 0 24px rgba(52,211,153,0.45); }
.signal-bear { color: #fb7185; text-shadow: 0 0 24px rgba(251,113,133,0.45); }

.stat-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.55rem 0;
    border-bottom: 1px solid rgba(255,255,255,0.06);
    font-size: 0.88rem;
}

.stat-row:last-child { border-bottom: none; }
.stat-key { color: #64748b; }
.stat-val {
    color: #e2e8f0;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
}

.footer-note {
    margin-top: 1rem;
    text-align: center;
    color: #475569;
    font-size: 0.78rem;
}

div[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0b1220 0%, #0f172a 100%);
    border-right: 1px solid rgba(255,255,255,0.06);
}

div[data-testid="stSidebar"] .stMarkdown h3 {
    color: #e2e8f0;
    font-weight: 700;
}

.stButton > button {
    width: 100%;
    border-radius: 12px;
    border: 1px solid rgba(0, 245, 212, 0.35);
    background: linear-gradient(135deg, rgba(0,245,212,0.18) 0%, rgba(0,245,212,0.08) 100%);
    color: #ecfeff;
    font-weight: 700;
    padding: 0.65rem 1rem;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    border-color: rgba(0, 245, 212, 0.65);
    box-shadow: 0 0 24px rgba(0, 245, 212, 0.25);
    color: #ffffff;
}
</style>
"""


def _ofi_series(order_book):
    bid = np.mean(order_book[: order_book.shape[0] // 2, :], axis=0)
    ask = np.mean(order_book[order_book.shape[0] // 2 :, :], axis=0)
    return bid - ask


def build_heatmap(order_book):
    fig = go.Figure(
        data=go.Heatmap(
            z=order_book,
            colorscale=[
                [0.0, "#0b1220"],
                [0.2, "#134e4a"],
                [0.45, "#0891b2"],
                [0.65, "#fbbf24"],
                [0.85, "#f72585"],
                [1.0, "#ffd60a"],
            ],
            showscale=True,
            colorbar=dict(
                title=dict(text="Depth", font=dict(color="#94a3b8")),
                tickfont=dict(color="#64748b"),
                len=0.85,
                thickness=14,
                outlinewidth=0,
            ),
            hovertemplate="Level %{y}<br>Tick %{x}<br>Size %{z:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Live Order Book Heatmap", font=dict(size=14, color="#e2e8f0")),
        xaxis=dict(title="Time (ticks)", gridcolor="rgba(148,163,184,0.08)", zeroline=False),
        yaxis=dict(title="Price level", gridcolor="rgba(148,163,184,0.08)", zeroline=False),
        height=420,
    )
    return fig


def build_depth_chart(order_book):
    mid = order_book.shape[0] // 2
    bid_depth = order_book[:mid, -1][::-1]
    ask_depth = order_book[mid:, -1]
    levels = np.arange(len(bid_depth))

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=levels,
            x=-bid_depth,
            orientation="h",
            name="Bid",
            marker=dict(color="rgba(52, 211, 153, 0.75)", line=dict(width=0)),
            hovertemplate="Bid depth %{x:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=levels + len(bid_depth),
            x=ask_depth,
            orientation="h",
            name="Ask",
            marker=dict(color="rgba(251, 113, 133, 0.75)", line=dict(width=0)),
            hovertemplate="Ask depth %{x:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Order Book Depth (Ladder)", font=dict(size=14, color="#e2e8f0")),
        barmode="overlay",
        xaxis=dict(title="Size", gridcolor="rgba(148,163,184,0.08)", zeroline=True, zerolinecolor="rgba(148,163,184,0.25)"),
        yaxis=dict(showticklabels=False, gridcolor="rgba(148,163,184,0.05)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color="#94a3b8")),
        height=280,
    )
    return fig


def build_ofi_timeline(order_book):
    series = _ofi_series(order_book)
    colors = ["#34d399" if v >= 0 else "#fb7185" for v in series]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(range(len(series))),
            y=series,
            mode="lines",
            line=dict(color="#67e8f9", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(103, 232, 249, 0.12)",
            name="OFI",
            hovertemplate="Tick %{x}<br>OFI %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=list(range(len(series))),
            y=series,
            marker_color=colors,
            opacity=0.35,
            name="Pressure",
            hovertemplate="Tick %{x}<br>Pressure %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Order Flow Imbalance Timeline", font=dict(size=14, color="#e2e8f0")),
        xaxis=dict(title="Time (ticks)", gridcolor="rgba(148,163,184,0.08)"),
        yaxis=dict(title="OFI", gridcolor="rgba(148,163,184,0.08)", zeroline=True, zerolinecolor="rgba(148,163,184,0.25)"),
        showlegend=False,
        height=260,
    )
    return fig


def build_gauge(conf, bullish):
    color = "#34d399" if bullish else "#fb7185"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=conf * 100,
            number=dict(suffix="%", font=dict(size=28, color="#f8fafc", family="JetBrains Mono")),
            title=dict(text="Model Confidence", font=dict(size=13, color="#94a3b8")),
            gauge=dict(
                axis=dict(range=[0, 100], tickwidth=1, tickcolor="#334155"),
                bar=dict(color=color, thickness=0.28),
                bgcolor="rgba(255,255,255,0.04)",
                borderwidth=0,
                steps=[
                    dict(range=[0, 40], color="rgba(251,113,133,0.15)"),
                    dict(range=[40, 70], color="rgba(251,191,36,0.15)"),
                    dict(range=[70, 100], color="rgba(52,211,153,0.18)"),
                ],
            ),
        )
    )
    layout = {**PLOT_LAYOUT, "height": 220, "margin": dict(l=20, r=20, t=40, b=10)}
    fig.update_layout(**layout)
    return fig


def metric_card(label, value, delta, delta_class):
    return f"""
    <div class="glass-card">
        <div class="card-label">{label}</div>
        <div class="card-value">{value}</div>
        <div class="{delta_class}">{delta}</div>
    </div>
    """


def run_app():
    st.set_page_config(
        page_title="Neural Order Flow Engine",
        layout="wide",
        page_icon="📈",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### ⚙️ Controls")
        symbol = st.selectbox("Symbol", ["BTC-USD", "ETH-USD", "SPY", "AAPL", "NQ=F"], index=0)
        tick_speed = st.slider("Simulated tick speed", 1, 10, 4)
        show_depth = st.toggle("Show depth ladder", value=True)
        refresh = st.button("↻ Refresh market snapshot", use_container_width=True)
        st.markdown("---")
        st.markdown("**Research mode**")
        st.caption("Synthetic order book with ML direction scoring. For education and prototyping only.")

    if refresh or "tick" not in st.session_state:
        st.session_state.tick = 0
    if refresh:
        st.session_state.tick += 1

    seed = 42 + st.session_state.tick
    np.random.seed(seed)

    data = get_synthetic_orderbook()
    order_book = simulate_order_book(data)
    ofi, imbalance = calculate_ofi(order_book)
    pred, conf = ml_predict(ofi, imbalance)
    bullish = pred > 0
    ofi_series = _ofi_series(order_book)
    mid = order_book.shape[0] // 2
    spread = float(np.mean(order_book[mid:, -1]) - np.mean(order_book[:mid, -1]))
    mid_price = 100.0 + ofi * 0.01

    st.markdown(
        f"""
        <div class="hero">
            <h1>Neural Order Flow Prediction Engine</h1>
            <p>Cinematic quant dashboard — microstructure signals, live-style depth, and ML direction scoring.</p>
            <div class="badges">
                <span class="badge badge-live">● Live Sim</span>
                <span class="badge badge-synth">Synthetic Feed</span>
                <span class="badge badge-ml">Random Forest</span>
                <span class="badge badge-synth">{symbol}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(metric_card("Mid Price", f"${mid_price:,.2f}", f"Spread {spread:+.3f}", "card-delta-neutral"), unsafe_allow_html=True)
    with m2:
        st.markdown(metric_card("Order Flow Imbalance", f"{ofi:+.3f}", "Bid vs ask pressure", "card-delta-up" if ofi >= 0 else "card-delta-down"), unsafe_allow_html=True)
    with m3:
        st.markdown(metric_card("Book Imbalance", f"{imbalance:+.3f}", "Depth asymmetry", "card-delta-up" if imbalance >= 0 else "card-delta-down"), unsafe_allow_html=True)
    with m4:
        st.markdown(metric_card("Tick Rate", f"{tick_speed}x", "Simulation speed", "card-delta-neutral"), unsafe_allow_html=True)

    left, right = st.columns([2.1, 1], gap="large")

    with left:
        st.markdown('<div class="panel-wrap">', unsafe_allow_html=True)
        st.plotly_chart(build_heatmap(order_book), width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="panel-wrap" style="margin-top:1rem;">', unsafe_allow_html=True)
        st.plotly_chart(build_ofi_timeline(order_book), width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        signal_class = "signal-bull" if bullish else "signal-bear"
        signal_text = "Bullish Pressure" if bullish else "Bearish Pressure"
        signal_icon = "▲" if bullish else "▼"

        st.markdown(
            f"""
            <div class="signal-box">
                <div class="signal-icon">{signal_icon}</div>
                <div class="signal-label">Next Move Signal</div>
                <div class="signal-action {signal_class}">{signal_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="panel-wrap">', unsafe_allow_html=True)
        st.plotly_chart(build_gauge(conf, bullish), width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown(
            f"""
            <div class="glass-card" style="margin-top:0.85rem;">
                <div class="panel-title">Microstructure Stats</div>
                <div class="stat-row"><span class="stat-key">OFI mean</span><span class="stat-val">{ofi:+.4f}</span></div>
                <div class="stat-row"><span class="stat-key">OFI max</span><span class="stat-val">{float(np.max(ofi_series)):+.4f}</span></div>
                <div class="stat-row"><span class="stat-key">OFI min</span><span class="stat-val">{float(np.min(ofi_series)):+.4f}</span></div>
                <div class="stat-row"><span class="stat-key">Confidence</span><span class="stat-val">{conf*100:.1f}%</span></div>
                <div class="stat-row"><span class="stat-key">Book levels</span><span class="stat-val">{order_book.shape[0]}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if show_depth:
            st.markdown('<div class="panel-wrap" style="margin-top:0.85rem;">', unsafe_allow_html=True)
            st.plotly_chart(build_depth_chart(order_book), width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        '<div class="footer-note">Neon glass UI · synthetic order flow · for research &amp; education only</div>',
        unsafe_allow_html=True,
    )


run_app()
