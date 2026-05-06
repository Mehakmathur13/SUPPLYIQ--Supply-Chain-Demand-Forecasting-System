"""
╔══════════════════════════════════════════════════════════════════════╗
║        AI Supply Chain Intelligence Platform                  ║
║  XGBoost Forecasting · AI Chat · Anomaly Detection · Multi-Industry  ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import json, os, re, io
import warnings
warnings.filterwarnings("ignore")

# ── backend imports ────────────────────────────────────────────────────
from backend.data_loader   import load_data
from backend.ml_engine     import train_forecast_model, predict_demand, detect_anomalies
from backend.inventory     import InventoryManager
from backend.alerts        import AlertEngine
from backend.report        import generate_pdf_report
from backend.basket        import run_basket_analysis
from backend.festival_api  import get_festivals
from backend.ai_chat       import ask_ai_assistant
from config.industry       import INDUSTRY_PROFILES

# ══════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="SupplyIQ — AI Supply Chain Platform",
    layout="wide",
    page_icon="🔮",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════
# GLOBAL CSS
# ══════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=Space+Mono:wght@400;700&family=Inter:wght@300;400;500;600&display=swap');

:root {
  --bg:        #07080f;
  --surface:   #0e1120;
  --card:      #141829;
  --border:    #1e2540;
  --cyan:      #00f5d4;
  --violet:    #7c3aed;
  --amber:     #fbbf24;
  --rose:      #f43f5e;
  --green:     #10b981;
  --muted:     #6b7280;
  --text:      #e2e8f0;
  --heading:   #f8fafc;
}

.stApp { background: var(--bg); font-family: 'Inter', sans-serif; }
.stApp > header { background: transparent !important; }

/* sidebar */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* hide streamlit chrome */
#MainMenu, footer, .stDeployButton { display:none !important; }

/* cards */
.kpi-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 22px 20px;
    text-align: center;
    transition: border-color .2s;
}
.kpi-card:hover { border-color: var(--cyan); }
.kpi-label { font-family:'Space Mono',monospace; font-size:.72rem; color:var(--muted); letter-spacing:.1em; text-transform:uppercase; margin-bottom:6px; }
.kpi-value { font-family:'Syne',sans-serif; font-size:2rem; font-weight:800; margin:0; }
.kpi-delta { font-size:.78rem; margin-top:4px; }

/* section headers */
.sec-title {
    font-family:'Syne',sans-serif; font-size:1.25rem; font-weight:700;
    color:var(--heading); margin:36px 0 16px 0;
    display:flex; align-items:center; gap:10px;
}
.sec-title::after {
    content:''; flex:1; height:1px; background:var(--border);
}

/* alert banners */
.alert-red  { background:#1f0a0e; border:1px solid var(--rose);  border-radius:12px; padding:12px 18px; color:#fda4af; margin-bottom:10px; }
.alert-amber{ background:#1a1200; border:1px solid var(--amber); border-radius:12px; padding:12px 18px; color:#fde68a; margin-bottom:10px; }
.alert-green{ background:#061a0f; border:1px solid var(--green); border-radius:12px; padding:12px 18px; color:#6ee7b7; margin-bottom:10px; }

/* chat */
.chat-msg-user { background:#1a1f35; border-radius:12px; padding:12px 16px; margin-bottom:8px; color:var(--text); }
.chat-msg-ai   { background:#0d1f2d; border-left:3px solid var(--cyan); border-radius:0 12px 12px 0; padding:12px 16px; margin-bottom:8px; color:var(--text); }

/* login */
.login-wrap {
    max-width:440px; margin:60px auto;
    background:var(--card); border:1px solid var(--border);
    border-radius:24px; padding:50px 44px;
    box-shadow: 0 30px 80px rgba(0,0,0,.7);
}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
# SESSION STATE INIT
# ══════════════════════════════════════════════════════════════════════
def init_state():
    defaults = {
        "logged_in": False, "role": None, "username": "",
        "chat_history": [], "model_cache": {},
        "anomalies": None, "basket_rules": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ══════════════════════════════════════════════════════════════════════
# LOGIN SCREEN
# ══════════════════════════════════════════════════════════════════════
USERS = {
    "admin":   {"password": "admin123",   "role": "admin",   "label": "Admin — Full Access"},
    "manager": {"password": "manager123", "role": "manager", "label": "Store Manager"},
    "viewer":  {"password": "view123",    "role": "viewer",  "label": "Read-Only Viewer"},
}

if not st.session_state.logged_in:
    st.markdown('<div class="login-wrap">', unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align:center;margin-bottom:32px">
      <div style="font-size:2.8rem">🔮</div>
      <h1 style="font-family:Syne,sans-serif;font-size:2rem;font-weight:800;color:#f8fafc;margin:8px 0 4px">SupplyIQ</h1>
      <p style="color:#6b7280;font-size:.9rem;margin:0">AI-Powered Supply Chain Intelligence</p>
    </div>
    """, unsafe_allow_html=True)

    username = st.text_input("Username", placeholder="admin / manager / viewer")
    password = st.text_input("Password", type="password", placeholder="••••••••")

    if st.button("Sign In →", type="primary", use_container_width=True):
        user = USERS.get(username)
        if user and user["password"] == password:
            st.session_state.logged_in = True
            st.session_state.username  = username
            st.session_state.role      = user["role"]
            st.rerun()
        else:
            st.error("Invalid credentials")

    st.caption("Demo: admin/admin123 · manager/manager123 · viewer/view123")
    st.markdown('</div>', unsafe_allow_html=True)
    st.stop()


# ══════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(f"""
    <div style="padding:16px 0 24px">
      <div style="font-family:Syne,sans-serif;font-size:1.4rem;font-weight:800;color:#f8fafc">🔮 SupplyIQ</div>
      <div style="font-size:.75rem;color:#6b7280;margin-top:2px">
        {st.session_state.username} · <span style="color:#00f5d4">{st.session_state.role.upper()}</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**📂 Data Source**")
    uploaded = st.file_uploader("Upload CSV", type=["csv","xls","xlsx"], label_visibility="collapsed")

    st.markdown("**🏭 Industry Profile**")
    industry = st.selectbox("Industry", list(INDUSTRY_PROFILES.keys()), label_visibility="collapsed")
    profile  = INDUSTRY_PROFILES[industry]

    st.markdown("**🔧 Filters**")
    # Store filter — managers see only their store
    all_stores = [1, 2, 3, 4, 5]
    if st.session_state.role == "manager":
        store_opts = [1]   # restrict to store 1 for demo
    else:
        store_opts = all_stores
    selected_store = st.selectbox("Store", store_opts)
    selected_product = st.selectbox("Product", ["All"] + profile["products"])

    st.markdown("**📅 Date Range**")
    date_from = st.date_input("From", value=datetime(2023,1,1))
    date_to   = st.date_input("To",   value=datetime(2023,3,1))

    st.divider()

    page = st.radio("Navigation", [
        "📊 Dashboard",
        "🤖 AI Forecast",
        "🚨 Anomaly Detection",
        "🛒 Basket Analysis",
        "🗺 Geo Heatmap",
        "💬 AI Assistant",
        "📋 Reports",
    ], label_visibility="collapsed")

    st.divider()
    if st.button("🚪 Logout", use_container_width=True):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()


# ══════════════════════════════════════════════════════════════════════
# LOAD & PREPARE DATA
# ══════════════════════════════════════════════════════════════════════
df_raw = load_data(uploaded)

if df_raw is None or df_raw.empty:
    st.warning("⚠️ Please upload your supply chain CSV to begin.")
    st.stop()

df = df_raw.copy()
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df = df.dropna(subset=["Date","Sales"])
df = df[(df["Date"].dt.date >= date_from) & (df["Date"].dt.date <= date_to)]
df["Festival"] = df["Festival"].fillna("None")

# apply filters
df_store = df[df["Store_ID"] == selected_store].copy()
if selected_product != "All":
    df_filtered = df_store[df_store["Product"] == selected_product].copy()
else:
    df_filtered = df_store.copy()

# inventory manager
inv = InventoryManager(df)
alerts = AlertEngine(df, profile)


# ══════════════════════════════════════════════════════════════════════
# HELPER: PLOTLY DARK LAYOUT
# ══════════════════════════════════════════════════════════════════════
CHART_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter", color="#94a3b8"),
    margin=dict(l=20, r=20, t=40, b=20),
)


# ══════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ══════════════════════════════════════════════════════════════════════
if page == "📊 Dashboard":
    st.markdown(f"""
    <div style="margin-bottom:28px">
      <h1 style="font-family:Syne,sans-serif;font-size:2.2rem;font-weight:800;color:#f8fafc;margin:0">
        Supply Chain Dashboard
      </h1>
      <p style="color:#6b7280;margin:4px 0 0">
        {industry} Profile · Store {selected_store} · {date_from} → {date_to}
        &nbsp;|&nbsp; {datetime.now().strftime('%d %b %Y, %I:%M %p')}
      </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Alerts ──────────────────────────────────────────────────────
    active_alerts = alerts.get_active_alerts(selected_store)
    if active_alerts:
        for a in active_alerts[:3]:
            css = "alert-red" if a["level"]=="critical" else "alert-amber"
            icon = "🔴" if a["level"]=="critical" else "🟡"
            st.markdown(f'<div class="{css}">{icon} {a["message"]}</div>', unsafe_allow_html=True)

    # ── KPIs ─────────────────────────────────────────────────────────
    st.markdown('<div class="sec-title">📈 Key Metrics</div>', unsafe_allow_html=True)
    total_sales  = df_filtered["Sales"].sum()
    avg_daily    = df_filtered.groupby("Date")["Sales"].sum().mean()
    pred_7d      = int(avg_daily * 7)
    pred_30d     = int(avg_daily * 30)
    top_product  = df_filtered.groupby("Product")["Sales"].sum().idxmax() if not df_filtered.empty else "—"
    total_stores = df["Store_ID"].nunique()
    avg_customers= df_filtered["Daily_Customers"].mean() if "Daily_Customers" in df_filtered.columns else 0

    c1,c2,c3,c4,c5 = st.columns(5, gap="small")
    kpis = [
        (c1, "Total Sales",      f"{total_sales:,.0f}",   "#00f5d4"),
        (c2, "7-Day Forecast",   f"{pred_7d:,}",          "#7c3aed"),
        (c3, "30-Day Forecast",  f"{pred_30d:,}",         "#a78bfa"),
        (c4, "Top Product",      top_product,             "#f43f5e"),
        (c5, "Avg Daily Cust.",  f"{avg_customers:.0f}",  "#fbbf24"),
    ]
    for col, label, val, color in kpis:
        with col:
            st.markdown(f"""
            <div class="kpi-card">
              <div class="kpi-label">{label}</div>
              <p class="kpi-value" style="color:{color}">{val}</p>
            </div>
            """, unsafe_allow_html=True)

    # ── Charts row 1 ────────────────────────────────────────────────
    st.markdown('<div class="sec-title">📉 Sales Trend</div>', unsafe_allow_html=True)
    daily = df_filtered.groupby("Date")["Sales"].sum().reset_index()
    fig_line = px.line(daily, x="Date", y="Sales", line_shape="spline",
                       color_discrete_sequence=["#00f5d4"])
    fig_line.update_traces(line_width=2.5, fill="tozeroy",
                           fillcolor="rgba(0,245,212,0.07)")
    fig_line.update_layout(**CHART_LAYOUT, height=340)
    st.plotly_chart(fig_line, use_container_width=True)

    col_a, col_b = st.columns(2, gap="medium")
    with col_a:
        st.markdown('<div class="sec-title">🥧 Product Share</div>', unsafe_allow_html=True)
        prod_sales = df_filtered.groupby("Product")["Sales"].sum().reset_index()
        fig_pie = px.pie(prod_sales, values="Sales", names="Product", hole=.55,
                         color_discrete_sequence=["#00f5d4","#7c3aed","#f43f5e","#fbbf24","#10b981"])
        fig_pie.update_layout(**CHART_LAYOUT, height=320)
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        st.markdown('<div class="sec-title">🏆 Product Performance</div>', unsafe_allow_html=True)
        prod_sales_sorted = prod_sales.sort_values("Sales", ascending=True)
        fig_bar = px.bar(prod_sales_sorted, x="Sales", y="Product", orientation="h",
                         color="Sales", color_continuous_scale=["#1e2540","#7c3aed","#00f5d4"],
                         text="Sales")
        fig_bar.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
        fig_bar.update_layout(**CHART_LAYOUT, height=320, showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── Festival impact ─────────────────────────────────────────────
    st.markdown('<div class="sec-title">🎉 Festival Impact on Sales</div>', unsafe_allow_html=True)
    fest_df = df_filtered[df_filtered["Festival"]!="None"].copy()
    if not fest_df.empty:
        fest_avg = fest_df.groupby("Festival")["Sales"].mean().reset_index()
        no_fest  = df_filtered[df_filtered["Festival"]=="None"]["Sales"].mean()
        fest_avg["vs_baseline"] = ((fest_avg["Sales"] - no_fest) / no_fest * 100).round(1)
        fig_fest = px.bar(fest_avg, x="Festival", y="vs_baseline",
                          color="vs_baseline", text="vs_baseline",
                          color_continuous_scale=["#f43f5e","#fbbf24","#10b981"],
                          labels={"vs_baseline":"% vs Normal Days"})
        fig_fest.update_traces(texttemplate="%{text:+.1f}%", textposition="outside")
        fig_fest.update_layout(**CHART_LAYOUT, height=280)
        st.plotly_chart(fig_fest, use_container_width=True)

    # ── Demand Simulator ────────────────────────────────────────────
    st.markdown('<div class="sec-title">🎮 Demand Simulator</div>', unsafe_allow_html=True)
    sc1, sc2, sc3 = st.columns(3, gap="medium")
    with sc1:
        sim_festival = st.selectbox("Festival Boost", ["None","Diwali","Holi","Eid","Christmas"])
    with sc2:
        sim_temp = st.slider("Temperature (°C)", 10, 45, 30)
    with sc3:
        sim_stock = st.number_input("Current Stock", value=500, step=50)

    if st.button("▶  Run Simulation", type="primary"):
        sim = pred_7d
        boosts = {"Diwali":1.40,"Holi":1.20,"Eid":1.25,"Christmas":1.15}
        if sim_festival in boosts: sim = int(sim * boosts[sim_festival])
        if sim_temp > 35: sim = int(sim * 1.10)
        elif sim_temp < 20: sim = int(sim * 0.90)
        gap = sim - sim_stock
        if gap > 0:
            st.markdown(f'<div class="alert-red">⚠️ Stock shortage: need <b>{gap:,}</b> more units. Reorder NOW.</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="alert-green">✅ Stock sufficient. Simulated demand: <b>{sim:,}</b> units | Surplus: <b>{abs(gap):,}</b></div>', unsafe_allow_html=True)

    # ── Upcoming festivals ──────────────────────────────────────────
    st.markdown('<div class="sec-title">📅 Upcoming Indian Festivals</div>', unsafe_allow_html=True)
    festivals = get_festivals()
    for _, row in festivals.iterrows():
        st.markdown(f"""
        <div style="background:#141829;border:1px solid #1e2540;border-radius:12px;
                    padding:14px 18px;margin-bottom:8px;display:flex;justify-content:space-between;align-items:center">
          <div>
            <span style="font-weight:600;color:#f8fafc">{row['Festival']}</span>
            <span style="color:#6b7280;font-size:.85rem;margin-left:12px">{row['Date']}</span>
          </div>
          <div style="color:#a78bfa;font-size:.85rem">{row['Impact']}</div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
# PAGE: AI FORECAST (XGBoost / Prophet-style)
# ══════════════════════════════════════════════════════════════════════
elif page == "🤖 AI Forecast":
    st.markdown('<h1 style="font-family:Syne,sans-serif;font-size:2rem;font-weight:800;color:#f8fafc">🤖 AI Demand Forecasting</h1>', unsafe_allow_html=True)
    st.caption("XGBoost model trained on Temperature, Festival, Customer Count, Items Available")

    if df_filtered.empty or len(df_filtered) < 14:
        st.warning("Need at least 14 data points to train the model.")
        st.stop()

    col_cfg1, col_cfg2 = st.columns(2)
    with col_cfg1:
        forecast_days = st.slider("Forecast Horizon (days)", 7, 90, 30)
    with col_cfg2:
        model_type = st.radio("Model", ["XGBoost", "Linear Baseline"], horizontal=True)

    if st.button("🚀 Train & Forecast", type="primary"):
        with st.spinner("Training model on your data..."):
            result = train_forecast_model(df_filtered, forecast_days, model_type)
            st.session_state["forecast_result"] = result

    result = st.session_state.get("forecast_result")
    if result:
        m = result["metrics"]
        mc1, mc2, mc3 = st.columns(3)
        for col, label, val, color in [
            (mc1, "MAE",  f'{m["mae"]:.1f}',  "#00f5d4"),
            (mc2, "RMSE", f'{m["rmse"]:.1f}', "#7c3aed"),
            (mc3, "R²",   f'{m["r2"]:.3f}',   "#fbbf24"),
        ]:
            with col:
                st.markdown(f'<div class="kpi-card"><div class="kpi-label">{label}</div><p class="kpi-value" style="color:{color}">{val}</p></div>', unsafe_allow_html=True)

        st.markdown('<div class="sec-title">📈 Forecast vs Actual</div>', unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=result["actual_dates"], y=result["actual_vals"],
                                 name="Actual", line=dict(color="#00f5d4", width=2)))
        fig.add_trace(go.Scatter(x=result["forecast_dates"], y=result["forecast_vals"],
                                 name="Forecast", line=dict(color="#7c3aed", width=2, dash="dot")))
        if "upper" in result:
            fig.add_trace(go.Scatter(x=result["forecast_dates"], y=result["upper"],
                                     fill=None, mode="lines", line=dict(width=0), showlegend=False))
            fig.add_trace(go.Scatter(x=result["forecast_dates"], y=result["lower"],
                                     fill="tonexty", mode="lines", line=dict(width=0),
                                     fillcolor="rgba(124,58,237,0.12)", name="95% CI"))
        fig.update_layout(**CHART_LAYOUT, height=420, legend=dict(orientation="h"))
        st.plotly_chart(fig, use_container_width=True)

        st.markdown('<div class="sec-title">📋 Feature Importance</div>', unsafe_allow_html=True)
        if result.get("feature_importance"):
            fi = pd.DataFrame(result["feature_importance"].items(), columns=["Feature","Importance"])
            fi = fi.sort_values("Importance", ascending=True)
            fig_fi = px.bar(fi, x="Importance", y="Feature", orientation="h",
                            color="Importance", color_continuous_scale=["#1e2540","#7c3aed"])
            fig_fi.update_layout(**CHART_LAYOUT, height=280)
            st.plotly_chart(fig_fi, use_container_width=True)

        # Supplier lead time recommendation
        st.markdown('<div class="sec-title">📦 Reorder Recommendation</div>', unsafe_allow_html=True)
        avg_forecast = np.mean(result["forecast_vals"])
        col_r1, col_r2 = st.columns(2)
        with col_r1:
            lead_time = st.number_input("Supplier Lead Time (days)", value=5, min_value=1, max_value=30)
            safety    = st.number_input("Safety Buffer (days)",      value=3, min_value=0, max_value=14)
        with col_r2:
            reorder_point = avg_forecast * (lead_time + safety)
            st.markdown(f"""
            <div class="kpi-card" style="margin-top:20px">
              <div class="kpi-label">Reorder Point</div>
              <p class="kpi-value" style="color:#fbbf24">{reorder_point:,.0f}</p>
              <div class="kpi-delta" style="color:#6b7280">
                Avg forecast/day × (lead_time + safety)
              </div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
# PAGE: ANOMALY DETECTION
# ══════════════════════════════════════════════════════════════════════
elif page == "🚨 Anomaly Detection":
    st.markdown('<h1 style="font-family:Syne,sans-serif;font-size:2rem;font-weight:800;color:#f8fafc">🚨 Anomaly Detection</h1>', unsafe_allow_html=True)
    st.caption("Isolation Forest + rolling Z-score flags unusual sales spikes or drops")

    sensitivity = st.slider("Detection Sensitivity", 0.01, 0.20, 0.05,
                            help="Lower = fewer but stronger anomalies")

    if st.button("🔍 Detect Anomalies", type="primary"):
        with st.spinner("Running anomaly detection..."):
            result = detect_anomalies(df_filtered, contamination=sensitivity)
            st.session_state["anomalies"] = result

    result = st.session_state.get("anomalies")
    if result is not None:
        n_anomalies = result["anomaly"].sum()
        st.markdown(f'<div class="alert-amber">⚡ Found <b>{n_anomalies}</b> anomalous sales events in the selected window.</div>', unsafe_allow_html=True)

        fig = go.Figure()
        normal  = result[result["anomaly"]==0]
        abnormal= result[result["anomaly"]==1]
        fig.add_trace(go.Scatter(x=normal["Date"], y=normal["Sales"],
                                 mode="markers", name="Normal",
                                 marker=dict(color="#00f5d4", size=5, opacity=.6)))
        fig.add_trace(go.Scatter(x=abnormal["Date"], y=abnormal["Sales"],
                                 mode="markers", name="Anomaly",
                                 marker=dict(color="#f43f5e", size=10, symbol="x")))
        fig.update_layout(**CHART_LAYOUT, height=400)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Flagged Events**")
        st.dataframe(
            abnormal[["Date","Product","Sales","Temperature"]].sort_values("Sales", ascending=False),
            use_container_width=True, hide_index=True
        )


# ══════════════════════════════════════════════════════════════════════
# PAGE: BASKET ANALYSIS
# ══════════════════════════════════════════════════════════════════════
elif page == "🛒 Basket Analysis":
    st.markdown('<h1 style="font-family:Syne,sans-serif;font-size:2rem;font-weight:800;color:#f8fafc">🛒 Basket Analysis</h1>', unsafe_allow_html=True)
    st.caption("Association rules: which products sell together → smarter bundled procurement")

    min_support = st.slider("Min Support", 0.01, 0.5, 0.1)
    min_confidence = st.slider("Min Confidence", 0.1, 1.0, 0.5)

    if st.button("🔗 Run Basket Analysis", type="primary"):
        with st.spinner("Mining association rules..."):
            rules = run_basket_analysis(df_store, min_support, min_confidence)
            st.session_state["basket_rules"] = rules

    rules = st.session_state.get("basket_rules")
    if rules is not None:
        if rules.empty:
            st.info("No strong rules found. Try lowering support/confidence thresholds.")
        else:
            st.success(f"Found **{len(rules)}** association rules")
            rules_display = rules[["antecedents","consequents","support","confidence","lift"]].copy()
            rules_display["antecedents"]  = rules_display["antecedents"].apply(lambda x: ", ".join(list(x)))
            rules_display["consequents"]  = rules_display["consequents"].apply(lambda x: ", ".join(list(x)))
            rules_display = rules_display.sort_values("lift", ascending=False)
            st.dataframe(rules_display.round(3), use_container_width=True, hide_index=True)

            # Top rule highlight
            top = rules_display.iloc[0]
            st.markdown(f"""
            <div class="alert-green">
              💡 <b>Top Insight:</b> Customers who buy <b>{top['antecedents']}</b> also buy
              <b>{top['consequents']}</b> with <b>{top['confidence']*100:.0f}%</b> confidence
              (lift: {top['lift']:.2f}×). Consider bundled procurement for these products.
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
# PAGE: GEO HEATMAP
# ══════════════════════════════════════════════════════════════════════
elif page == "🗺 Geo Heatmap":
    st.markdown('<h1 style="font-family:Syne,sans-serif;font-size:2rem;font-weight:800;color:#f8fafc">🗺 Geographic Demand Analysis</h1>', unsafe_allow_html=True)
    st.caption("Area-level demand hotspots for procurement and logistics planning")

    area_sales = df_filtered.groupby("Area")["Sales"].sum().reset_index()
    area_sales["area_rank"] = area_sales["Sales"].rank(pct=True)

    fig_scatter = px.scatter(
        area_sales, x="Area", y="Sales",
        color="Sales", size="Sales",
        color_continuous_scale=["#1e2540","#7c3aed","#00f5d4","#fbbf24"],
        title="Sales by Area Code",
        labels={"Area":"Area Code","Sales":"Total Sales"},
    )
    fig_scatter.update_layout(**CHART_LAYOUT, height=450)
    st.plotly_chart(fig_scatter, use_container_width=True)

    # Histogram of area distribution
    fig_hist = px.histogram(area_sales, x="Sales", nbins=30,
                            color_discrete_sequence=["#7c3aed"],
                            title="Sales Distribution Across Areas")
    fig_hist.update_layout(**CHART_LAYOUT, height=300)
    st.plotly_chart(fig_hist, use_container_width=True)

    top_areas = area_sales.nlargest(10, "Sales")
    st.markdown("**Top 10 Demand Zones**")
    st.dataframe(top_areas, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════
# PAGE: AI ASSISTANT (Claude-powered chat)
# ══════════════════════════════════════════════════════════════════════
elif page == "💬 AI Assistant":
    st.markdown('<h1 style="font-family:Syne,sans-serif;font-size:2rem;font-weight:800;color:#f8fafc">💬 AI Supply Chain Assistant</h1>', unsafe_allow_html=True)
    st.caption("Ask anything about your supply chain — powered by Claude AI")

    # Render chat history
    for msg in st.session_state.chat_history:
        css = "chat-msg-user" if msg["role"]=="user" else "chat-msg-ai"
        icon = "👤" if msg["role"]=="user" else "🔮"
        st.markdown(f'<div class="{css}">{icon} {msg["content"]}</div>', unsafe_allow_html=True)

    # Quick prompts
    st.markdown("**Quick Questions:**")
    quick_cols = st.columns(3)
    quick_prompts = [
        "Why is demand spiking this week?",
        "Which product should I reorder first?",
        "Which store is underperforming?",
    ]
    for i, (col, prompt) in enumerate(zip(quick_cols, quick_prompts)):
        with col:
            if st.button(prompt, key=f"quick_{i}"):
                st.session_state._quick_prompt = prompt

    user_input = st.chat_input("Ask about your supply chain...")
    if not user_input and hasattr(st.session_state, "_quick_prompt"):
        user_input = st.session_state._quick_prompt
        del st.session_state._quick_prompt

    if user_input:
        st.session_state.chat_history.append({"role":"user","content":user_input})

        # Build context summary for the AI
        summary = f"""
Supply chain data context:
- Date range: {df_filtered['Date'].min().date()} to {df_filtered['Date'].max().date()}
- Store: {selected_store}, Products: {df_filtered['Product'].unique().tolist()}
- Total sales: {df_filtered['Sales'].sum():,.0f}
- Top product: {df_filtered.groupby('Product')['Sales'].sum().idxmax() if not df_filtered.empty else 'N/A'}
- Avg daily sales: {df_filtered.groupby('Date')['Sales'].sum().mean():.0f}
- Festival days in data: {(df_filtered['Festival']!='None').sum()}
"""
        with st.spinner("Thinking..."):
            response = ask_ai_assistant(user_input, summary, st.session_state.chat_history[:-1])

        st.session_state.chat_history.append({"role":"assistant","content":response})
        st.rerun()

    if st.button("🗑 Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()


# ══════════════════════════════════════════════════════════════════════
# PAGE: REPORTS
# ══════════════════════════════════════════════════════════════════════
elif page == "📋 Reports":
    st.markdown('<h1 style="font-family:Syne,sans-serif;font-size:2rem;font-weight:800;color:#f8fafc">📋 Report Generator</h1>', unsafe_allow_html=True)

    report_type = st.selectbox("Report Type", [
        "Executive Summary", "Inventory Status", "Forecast Report", "Festival Impact Analysis"
    ])

    col_e1, col_e2 = st.columns(2)
    with col_e1:
        export_format = st.radio("Export Format", ["PDF", "Excel", "Markdown"], horizontal=True)
    with col_e2:
        include_charts = st.checkbox("Include Charts", value=True)

    if st.button("📄 Generate Report", type="primary"):
        with st.spinner("Generating report..."):
            data_summary = {
                "store": selected_store,
                "industry": industry,
                "date_from": str(date_from),
                "date_to": str(date_to),
                "total_sales": int(df_filtered["Sales"].sum()),
                "avg_daily": float(df_filtered.groupby("Date")["Sales"].sum().mean()),
                "top_product": df_filtered.groupby("Product")["Sales"].sum().idxmax() if not df_filtered.empty else "N/A",
                "products": df_filtered["Product"].unique().tolist(),
                "alerts": alerts.get_active_alerts(selected_store),
            }
            report_bytes, filename, mime = generate_pdf_report(
                df_filtered, data_summary, report_type, export_format
            )

        st.success("✅ Report ready!")
        st.download_button(
            label=f"⬇️ Download {export_format} Report",
            data=report_bytes,
            file_name=filename,
            mime=mime,
            use_container_width=True,
            type="primary",
        )

    # Supplier lead time tracker
    st.markdown('<div class="sec-title">🚚 Supplier Lead Time Tracker</div>', unsafe_allow_html=True)
    st.caption("Track supplier reliability to improve reorder calculations")

    if "suppliers" not in st.session_state:
        st.session_state.suppliers = pd.DataFrame({
            "Supplier": ["FoodCorp", "AgroIndia", "SpiceTrade"],
            "Product":  ["Rice",     "Wheat",     "Spices"],
            "Lead_Days": [5,          7,            10],
            "Reliability_%": [92,     87,           78],
        })

    edited = st.data_editor(
        st.session_state.suppliers,
        num_rows="dynamic", use_container_width=True,
        column_config={
            "Reliability_%": st.column_config.ProgressColumn(min_value=0, max_value=100)
        }
    )
    st.session_state.suppliers = edited