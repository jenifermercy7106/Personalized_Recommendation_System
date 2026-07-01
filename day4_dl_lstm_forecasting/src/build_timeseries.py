"""
build_timeseries.py
--------------------
Builds a daily demand (units sold) time series per product category from
the transactions data, for Day 4's LSTM + Attention demand forecasting.
"""
import pandas as pd


def build_daily_demand(transactions: pd.DataFrame) -> pd.DataFrame:
    df = transactions.copy()
    df["purchase_date"] = pd.to_datetime(df["purchase_date"])
    daily = df.groupby([pd.Grouper(key="purchase_date", freq="D"), "category"])["quantity"].sum().reset_index()
    daily = daily.rename(columns={"purchase_date": "date", "quantity": "units_sold"})
    return daily


def make_windows(series, window=14, horizon=1):
    """Turn a 1D series into (X, y) sliding windows for supervised LSTM training."""
    X, y = [], []
    for i in range(len(series) - window - horizon + 1):
        X.append(series[i:i + window])
        y.append(series[i + window:i + window + horizon])
    return X, y
