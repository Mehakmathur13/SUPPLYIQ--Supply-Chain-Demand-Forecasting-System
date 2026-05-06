# 🔮 SupplyIQ — AI Supply Chain Intelligence Platform v2.0

> XGBoost Demand Forecasting · AI Chat Assistant · Anomaly Detection · Multi-Industry · Role-Based Access

---

## 🚀 Quick Start (3 commands)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
streamlit run app.py

# 3. Open in browser
# http://localhost:8501
```

**Demo logins:**
| Username | Password | Role | Access |
|----------|----------|------|--------|
| `admin` | `admin123` | Admin | Full access — all stores, all features |
| `manager` | `manager123` | Manager | Store 1 only, read + simulate |
| `viewer` | `view123` | Viewer | Read-only dashboard |

---

## 📁 Project Structure

```
supply_chain_pro/
├── app.py                    ← Main app (6 pages, role routing)
├── requirements.txt
├── .streamlit/
│   └── config.toml           ← Dark theme config
├── backend/
│   ├── data_loader.py        ← CSV/XLS/XLSX upload + sample data
│   ├── ml_engine.py          ← XGBoost forecast + Isolation Forest
│   ├── inventory.py          ← Dynamic reorder calculations
│   ├── alerts.py             ← Trend-based smart alerts
│   ├── ai_chat.py            ← Claude AI assistant
│   ├── basket.py             ← Association rules (co-purchase analysis)
│   ├── festival_api.py       ← 17 Indian festivals + demand impact
│   └── report.py             ← PDF / Excel / Markdown exports
└── config/
    └── industry.py           ← 5 industry profiles
```

---

## ✨ Features

### 📊 Dashboard
- Real-time KPI cards (Total Sales, 7-day & 30-day forecast, Top Product, Customer Count)
- Interactive sales trend with spline chart
- Product pie chart + performance bar chart
- Festival impact analysis (% vs baseline)
- Demand simulator (festival + temperature adjustments)
- Upcoming Indian festivals calendar with demand impact %

### 🤖 AI Forecast (XGBoost)
- GradientBoosting model trained on Temperature, Festival, Customer Count, Items Available
- Lag features (1-day, 3-day, 7-day) + rolling averages
- Forecast vs Actual chart with 95% confidence intervals
- Feature importance visualization
- Dynamic reorder point = `avg_forecast × (lead_time + safety_buffer)`
- Model metrics: MAE, RMSE, R²

### 🚨 Anomaly Detection
- Isolation Forest algorithm (adjustable sensitivity)
- Rolling Z-score cross-validation
- Visual scatter with anomaly markers
- Flagged events table with context (festival, temperature)

### 🛒 Basket Analysis
- Association rules mining (mlxtend Apriori)
- Fallback to manual co-occurrence if mlxtend unavailable
- Adjustable support + confidence thresholds
- Top insight highlighted: "Product A + B bought together X% of the time"

### 🗺 Geo Heatmap
- Area-level demand scatter plot
- Sales distribution histogram
- Top 10 demand zones table

### 💬 AI Assistant
- Powered by Claude API
- Context-aware: knows your current store, date range, top products
- Quick-prompt buttons for common questions
- Full conversation history with multi-turn support

### 📋 Reports
- Export as **PDF** (reportlab), **Excel** (openpyxl), or **Markdown**
- Covers: Executive Summary, Inventory Status, Forecast Report, Festival Impact
- Supplier lead time tracker (editable table)

### 🏭 Multi-Industry Profiles
| Profile | Use Case |
|---------|----------|
| 🛒 Retail / FMCG | Grocery, kirana, supermarkets |
| 💊 Pharma | Pharmacies, hospitals |
| 🌾 Agriculture | Mandis, agri-input dealers |
| 🛍 E-Commerce | Fulfilment centres, online retail |
| 🏭 Manufacturing | Factories, B2B supply chains |

---

## 📦 CSV Format

Your CSV needs at minimum:

| Column | Type | Example |
|--------|------|---------|
| `Store_ID` | int | 1 |
| `Product` | str | Rice |
| `Date` | date | 2023-01-15 |
| `Sales` | int | 85000 |

Optional (improves ML accuracy):
- `Temperature` (°C)
- `Daily_Customers`
- `Items_Avail`
- `Festival`
- `Area`

If no file is uploaded, the app auto-generates rich sample data.

---

## ☁️ Deploy to Streamlit Cloud

1. Push this folder to a GitHub repo
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect repo → select `app.py`
4. Done ✅

For the AI assistant to work on Streamlit Cloud, add your Anthropic API key:
- Go to **App Settings → Secrets**
- Add: `ANTHROPIC_API_KEY = "sk-ant-..."`
- Update `backend/ai_chat.py` to use `st.secrets["ANTHROPIC_API_KEY"]` in the Authorization header

---

## 🔧 What Was Fixed vs Previous Version

| Issue | Fix |
|-------|-----|
| `daily_avg × 7` forecast | Replaced with XGBoost (R² ~0.7 on sample data) |
| Hardcoded `inventory.set_current_stock(28)` | Dynamic `InventoryManager` from live data |
| `admin/admin123` plaintext | Role-based system (admin/manager/viewer) |
| Static festival dataframe | 17 festivals with real demand impact percentages |
| `.md` download only | PDF + Excel + Markdown export |
| No anomaly detection | Isolation Forest with adjustable sensitivity |
| No basket analysis | Association rules (mlxtend + fallback) |
| No AI assistant | Claude API chat with data context |
| Single industry | 5 configurable industry profiles |

---

## 📄 License
MIT — free to use, modify, and deploy commercially.

Built with ❤️ using Streamlit · scikit-learn · Plotly · Claude API
