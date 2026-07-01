"""
feature_engineering.py
-----------------------
Builds the customer-level and transaction-level features used by:
- the K-Means customer segmentation model
- the Random Forest purchase-prediction model
"""

import pandas as pd
import numpy as np


def build_customer_features(transactions: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    """
    Create RFM-style features (Recency, Frequency, Monetary) plus a few
    extras for each customer. RFM is a classic, beginner-friendly and
    industry-standard way to summarize customer behavior.
    """
    snapshot_date = transactions["purchase_date"].max() + pd.Timedelta(days=1)

    agg = transactions.groupby("customer_id").agg(
        recency_days=("purchase_date", lambda x: (snapshot_date - x.max()).days),
        frequency=("transaction_id", "count"),
        monetary=("price", lambda x: (x * transactions.loc[x.index, "quantity"]).sum()),
        avg_order_value=("price", "mean"),
        favorite_category=("category", lambda x: x.mode().iloc[0] if not x.mode().empty else "Unknown"),
        avg_rating_given=("rating", "mean"),
    ).reset_index()

    df = agg.merge(customers[["customer_id", "age", "gender", "city"]], on="customer_id", how="left")
    df["avg_rating_given"] = df["avg_rating_given"].fillna(df["avg_rating_given"].median())
    return df


def add_transaction_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """
    Add per-transaction features used for purchase prediction:
    - total_value: price * quantity
    - day_of_week, month: seasonality signals
    - is_weekend: flag for weekend purchases
    """
    df = transactions.copy()
    df["total_value"] = df["price"] * df["quantity"]
    df["day_of_week"] = pd.to_datetime(df["purchase_date"]).dt.dayofweek
    df["month"] = pd.to_datetime(df["purchase_date"]).dt.month
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    return df
