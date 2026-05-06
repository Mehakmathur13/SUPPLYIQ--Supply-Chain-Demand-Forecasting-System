"""backend/festival_api.py — Indian festival calendar with demand impact estimates"""
import pandas as pd
from datetime import date


def get_festivals() -> pd.DataFrame:
    """Returns upcoming Indian festivals with expected demand impact."""
    data = [
        {"Festival": "Holi",              "Date": "14 Mar 2025", "Impact": "+20–35% on FMCG & Colors"},
        {"Festival": "Ram Navami",         "Date": "06 Apr 2025", "Impact": "+10% on Sweets & Fruits"},
        {"Festival": "Eid ul-Fitr",        "Date": "31 Mar 2025", "Impact": "+25–30% on Food & Apparel"},
        {"Festival": "Akshaya Tritiya",    "Date": "30 Apr 2025", "Impact": "+15% on Dry Fruits & Sweets"},
        {"Festival": "Eid ul-Adha",        "Date": "07 Jun 2025", "Impact": "+20% on Meat & Grains"},
        {"Festival": "Independence Day",   "Date": "15 Aug 2025", "Impact": "+5% general retail"},
        {"Festival": "Ganesh Chaturthi",   "Date": "27 Aug 2025", "Impact": "+18% on Flowers & Sweets"},
        {"Festival": "Navratri",           "Date": "02 Oct 2025", "Impact": "+22% on Grains & Dairy"},
        {"Festival": "Dussehra",           "Date": "02 Oct 2025", "Impact": "+15% on FMCG"},
        {"Festival": "Diwali",             "Date": "20 Oct 2025", "Impact": "+40–50% across all categories"},
        {"Festival": "Bhai Dooj",          "Date": "22 Oct 2025", "Impact": "+10% on Sweets"},
        {"Festival": "Chhath Puja",        "Date": "28 Oct 2025", "Impact": "+20% on Fruits & Grains"},
        {"Festival": "Christmas",          "Date": "25 Dec 2025", "Impact": "+15% on Bakery & Beverages"},
        {"Festival": "New Year",           "Date": "01 Jan 2026", "Impact": "+20% on Beverages & Snacks"},
        {"Festival": "Makar Sankranti",    "Date": "14 Jan 2026", "Impact": "+12% on Sesame & Rice"},
        {"Festival": "Republic Day",       "Date": "26 Jan 2026", "Impact": "+5% general retail"},
        {"Festival": "Maha Shivratri",     "Date": "26 Feb 2026", "Impact": "+10% on Dairy & Fruits"},
    ]
    return pd.DataFrame(data)
