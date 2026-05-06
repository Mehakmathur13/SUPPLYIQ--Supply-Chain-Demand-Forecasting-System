"""backend/basket.py — association rules via mlxtend (falls back gracefully)"""
import pandas as pd
import numpy as np


def run_basket_analysis(df: pd.DataFrame, min_support: float = 0.1,
                        min_confidence: float = 0.5) -> pd.DataFrame:
    try:
        from mlxtend.frequent_patterns import apriori, association_rules
        from mlxtend.preprocessing import TransactionEncoder

        # Build transactions: each date-store combo is a "basket"
        transactions = df.groupby(["Date", "Store_ID"])["Product"].apply(list).tolist()
        te = TransactionEncoder()
        te_array = te.fit_transform(transactions)
        basket_df = pd.DataFrame(te_array, columns=te.columns_)

        frequent = apriori(basket_df, min_support=min_support, use_colnames=True)
        if frequent.empty:
            return pd.DataFrame()

        rules = association_rules(frequent, metric="confidence", min_threshold=min_confidence)
        return rules

    except ImportError:
        # mlxtend not installed — return manual co-occurrence
        return _manual_cooccurrence(df, min_support, min_confidence)


def _manual_cooccurrence(df: pd.DataFrame, min_support: float,
                          min_confidence: float) -> pd.DataFrame:
    """Fallback: simple pairwise co-occurrence without mlxtend."""
    from itertools import combinations

    transactions = df.groupby(["Date","Store_ID"])["Product"].apply(set).tolist()
    n_total = len(transactions)
    counts  = {}
    pair_counts = {}

    for t in transactions:
        for item in t:
            counts[item] = counts.get(item, 0) + 1
        for a, b in combinations(sorted(t), 2):
            pair_counts[(a, b)] = pair_counts.get((a, b), 0) + 1

    rows = []
    for (a, b), cnt in pair_counts.items():
        support = cnt / n_total
        if support >= min_support:
            conf_ab = cnt / counts.get(a, 1)
            conf_ba = cnt / counts.get(b, 1)
            if conf_ab >= min_confidence:
                rows.append({
                    "antecedents": frozenset([a]),
                    "consequents": frozenset([b]),
                    "support": round(support, 3),
                    "confidence": round(conf_ab, 3),
                    "lift": round(conf_ab / (counts.get(b, 1) / n_total), 3),
                })
            if conf_ba >= min_confidence:
                rows.append({
                    "antecedents": frozenset([b]),
                    "consequents": frozenset([a]),
                    "support": round(support, 3),
                    "confidence": round(conf_ba, 3),
                    "lift": round(conf_ba / (counts.get(a, 1) / n_total), 3),
                })
    return pd.DataFrame(rows)
