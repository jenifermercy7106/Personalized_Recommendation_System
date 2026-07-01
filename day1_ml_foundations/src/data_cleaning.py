"""
data_cleaning.py
-----------------
Reusable data-cleaning functions for the e-commerce dataset.
Each function does ONE clear job and is commented so beginners can
follow exactly what is happening and why.
"""

import pandas as pd
import numpy as np


def load_raw_data(raw_dir):
    """Load the three raw CSV files into pandas DataFrames."""
    transactions = pd.read_csv(f"{raw_dir}/transactions.csv", parse_dates=["purchase_date"])
    customers = pd.read_csv(f"{raw_dir}/customers.csv", parse_dates=["signup_date"])
    products = pd.read_csv(f"{raw_dir}/products.csv")
    return transactions, customers, products


def clean_transactions(tx: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the transactions table:
    1. Drop exact duplicate rows.
    2. Standardize text columns (fix inconsistent casing like 'ELECTRONICS' vs 'Electronics').
    3. Fix obvious price outliers (data-entry errors, e.g. price * 100).
    4. Fill missing quantity with the median (a robust, beginner-friendly strategy).
    5. Fill missing price using the median price of that product's category.
    """
    df = tx.copy()

    # 1. Remove duplicates
    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed {before - len(df)} duplicate rows")

    # 2. Standardize category text casing
    df["category"] = df["category"].str.strip().str.title()

    # 3. Fix price outliers using the IQR (interquartile range) method per category
    # (vectorized with groupby().transform() so it works across all pandas versions)
    q1 = df.groupby("category")["price"].transform(lambda s: s.quantile(0.25))
    q3 = df.groupby("category")["price"].transform(lambda s: s.quantile(0.75))
    iqr = q3 - q1
    upper_bound = q3 + 3 * iqr  # generous bound so we only catch extreme errors
    median_by_cat = df.groupby("category")["price"].transform("median")
    outlier_mask = df["price"] > upper_bound
    df.loc[outlier_mask, "price"] = median_by_cat[outlier_mask]

    # 4. Fill missing quantity with overall median
    df["quantity"] = df["quantity"].fillna(df["quantity"].median())

    # 5. Fill missing price with category median
    df["price"] = df.groupby("category")["price"].transform(lambda s: s.fillna(s.median()))

    # Final safety net: drop any row still missing critical IDs
    df = df.dropna(subset=["customer_id", "product_id"])

    return df.reset_index(drop=True)


def clean_customers(customers: pd.DataFrame) -> pd.DataFrame:
    """Clean the customers table: fill missing ages with the median age."""
    df = customers.copy()
    df["age"] = df["age"].fillna(df["age"].median()).astype(int)
    return df


def clean_products(products: pd.DataFrame) -> pd.DataFrame:
    """Products table is already clean in this dataset, but we still
    defensively drop duplicates and missing product_ids."""
    df = products.copy()
    df = df.drop_duplicates(subset="product_id")
    df = df.dropna(subset=["product_id"])
    return df
