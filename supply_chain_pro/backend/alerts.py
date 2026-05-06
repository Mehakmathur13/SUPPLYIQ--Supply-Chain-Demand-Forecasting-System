"""backend/alerts.py — smart alert generation based on thresholds and trends"""
import pandas as pd
import numpy as np


class AlertEngine:
    def __init__(self, df: pd.DataFrame, profile: dict):
        self.df      = df
        self.profile = profile

    def get_active_alerts(self, store_id: int) -> list:
        alerts = []
        store_df = self.df[self.df["Store_ID"] == store_id].copy()
        if store_df.empty:
            return alerts

        threshold = self.profile.get("low_stock_threshold", 200)

        for product, grp in store_df.groupby("Product"):
            avg   = grp["Sales"].mean()
            last3 = grp.sort_values("Date").tail(3)["Sales"].mean()
            trend = ((last3 - avg) / avg * 100) if avg > 0 else 0

            if trend < -25:
                alerts.append({
                    "level":   "critical",
                    "message": f"📉 {product} at Store {store_id}: sales DOWN {abs(trend):.0f}% — check supply disruption",
                })
            elif trend > 40:
                alerts.append({
                    "level":   "warning",
                    "message": f"📈 {product} at Store {store_id}: demand spiking +{trend:.0f}% — consider emergency reorder",
                })

            items_avail = grp["Items_Avail"].mean() if "Items_Avail" in grp.columns else 999
            if items_avail < threshold:
                alerts.append({
                    "level":   "critical",
                    "message": f"⚠️ {product} at Store {store_id}: low availability ({items_avail:.0f} units) — reorder immediately",
                })

        return alerts[:5]  # cap at 5 alerts
