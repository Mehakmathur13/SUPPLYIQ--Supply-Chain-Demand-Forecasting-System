"""backend/inventory.py — dynamic inventory + reorder logic"""
import pandas as pd
import numpy as np


class InventoryManager:
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def get_stock_status(self, store_id: int) -> pd.DataFrame:
        store_df = self.df[self.df["Store_ID"] == store_id]
        product_stats = store_df.groupby("Product").agg(
            avg_daily_sales=("Sales", "mean"),
            total_sales=("Sales", "sum"),
            last_sales=("Sales", "last"),
        ).reset_index()
        # Simulate current stock as a derived estimate
        product_stats["estimated_stock"] = (product_stats["avg_daily_sales"] * 5).astype(int)
        product_stats["days_of_stock"]   = (
            product_stats["estimated_stock"] / product_stats["avg_daily_sales"].replace(0, 1)
        ).round(1)
        return product_stats

    def calculate_reorder_point(self, avg_daily_demand: float,
                                lead_time: int = 5, safety_days: int = 3) -> dict:
        reorder_point = avg_daily_demand * (lead_time + safety_days)
        return {
            "reorder_point": int(reorder_point),
            "lead_time":     lead_time,
            "safety_days":   safety_days,
            "avg_daily":     avg_daily_demand,
        }
