"""backend/data_loader.py — handles CSV / XLS / XLSX uploads + sample fallback"""
import pandas as pd
import numpy as np
import io
from datetime import datetime, timedelta

SAMPLE_STORES   = [1, 2, 3, 4, 5]
SAMPLE_PRODUCTS = ["Rice", "Oil", "Sugar", "Wheat", "Pulses"]
SAMPLE_FESTIVALS= [None, None, None, "Diwali", None, None, "Holi", None, None, "Eid"]


def _generate_sample_data() -> pd.DataFrame:
    """Return rich synthetic dataset so the app works without an upload."""
    rows = []
    rng  = np.random.default_rng(42)
    base_date = datetime(2023, 1, 1)
    for day_offset in range(60):
        date = base_date + timedelta(days=day_offset)
        festival = SAMPLE_FESTIVALS[day_offset % len(SAMPLE_FESTIVALS)]
        for store in SAMPLE_STORES:
            area_code = 1200 + store * 200 + rng.integers(0, 200)
            temp      = int(rng.integers(20, 40))
            customers = int(rng.integers(200, 600))
            for product in SAMPLE_PRODUCTS:
                base_sales = rng.integers(40_000, 90_000)
                if festival:          base_sales = int(base_sales * 1.3)
                if temp > 35:         base_sales = int(base_sales * 1.1)
                if product == "Rice": base_sales = int(base_sales * 1.2)
                rows.append({
                    "Store_ID": store,
                    "Product": product,
                    "Date": date.strftime("%Y-%m-%d"),
                    "Area": area_code,
                    "Items_Avail": int(rng.integers(100, 500)),
                    "Daily_Customers": customers,
                    "Temperature": temp,
                    "Festival": festival if festival else np.nan,
                    "Sales": base_sales,
                })
    return pd.DataFrame(rows)


def load_data(uploaded_file) -> pd.DataFrame:
    """Load from upload or return sample data."""
    if uploaded_file is None:
        return _generate_sample_data()
    try:
        name = uploaded_file.name.lower()
        if name.endswith(".csv") or name.endswith(".xls") and "csv" in name:
            # detect if it's actually a CSV saved as .xls
            raw = uploaded_file.read()
            try:
                df = pd.read_csv(io.BytesIO(raw))
            except Exception:
                df = pd.read_excel(io.BytesIO(raw))
        elif name.endswith(".xlsx") or name.endswith(".xlsm"):
            df = pd.read_excel(uploaded_file, engine="openpyxl")
        elif name.endswith(".xls"):
            raw = uploaded_file.read()
            try:
                df = pd.read_csv(io.BytesIO(raw))
            except Exception:
                df = pd.read_excel(io.BytesIO(raw))
        else:
            df = pd.read_csv(uploaded_file)

        # normalise column names
        df.columns = [c.strip().replace(" ", "_") for c in df.columns]
        required = {"Store_ID", "Product", "Date", "Sales"}
        if not required.issubset(set(df.columns)):
            return _generate_sample_data()
        return df
    except Exception:
        return _generate_sample_data()
