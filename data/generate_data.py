"""
generate_data.py
-----------------
Generates a realistic synthetic e-commerce dataset for the
Personalized E-commerce Product Recommendation and Discovery project.

Why synthetic data?
Public e-commerce datasets (like the "Online Retail" or "Olist" datasets)
are great, but they are large and licensing/download steps can be flaky
in an offline/educational environment. This script creates a dataset with
the SAME structure and realistic statistical properties, so every notebook
in this project runs end-to-end with no internet access required.

If you want to use a real dataset instead, see the README section
"Using a Real Public Dataset" for download instructions (Kaggle
"Online Retail II" / "Olist Brazilian E-Commerce" datasets follow a very
similar schema, so the notebooks will work with minimal changes).
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

# Reproducibility: always use the same random seed so results are stable
np.random.seed(42)

N_CUSTOMERS = 1500
N_PRODUCTS = 300
N_TRANSACTIONS = 20000

CATEGORIES = {
    "Electronics": ["Smartphone", "Laptop", "Headphones", "Smartwatch", "Tablet", "Camera"],
    "Fashion": ["T-Shirt", "Jeans", "Sneakers", "Jacket", "Dress", "Handbag"],
    "Home": ["Blender", "Vacuum Cleaner", "Bedsheet", "Lamp", "Sofa", "Curtains"],
    "Beauty": ["Lipstick", "Perfume", "Face Cream", "Shampoo", "Sunscreen", "Hair Dryer"],
    "Sports": ["Yoga Mat", "Dumbbells", "Cricket Bat", "Football", "Running Shoes", "Bicycle"],
    "Books": ["Fiction Novel", "Self-Help", "Biography", "Cookbook", "Comics", "Textbook"],
}

CITIES = ["Mumbai", "Delhi", "Bangalore", "Pune", "Chennai", "Hyderabad", "Kolkata", "Ahmedabad"]
GENDERS = ["Male", "Female", "Other"]


def generate_products():
    """Create the product catalog with category, sub-category, price and rating."""
    rows = []
    pid = 1000
    for category, subcats in CATEGORIES.items():
        for sub in subcats:
            # multiple product variants per sub-category
            n_variants = N_PRODUCTS // (len(CATEGORIES) * len(subcats)) + 1
            for v in range(n_variants):
                pid += 1
                base_price = {
                    "Electronics": (2000, 80000),
                    "Fashion": (300, 5000),
                    "Home": (500, 25000),
                    "Beauty": (150, 3000),
                    "Sports": (300, 15000),
                    "Books": (100, 1200),
                }[category]
                price = round(np.random.uniform(*base_price), 2)
                rating = round(np.clip(np.random.normal(4.0, 0.6), 1, 5), 1)
                rows.append({
                    "product_id": pid,
                    "product_name": f"{sub} - Model {v+1}",
                    "category": category,
                    "sub_category": sub,
                    "price": price,
                    "avg_rating": rating,
                    "brand": f"Brand_{np.random.randint(1, 25)}",
                })
    df = pd.DataFrame(rows)
    if len(df) > N_PRODUCTS:
        df = df.sample(N_PRODUCTS, random_state=42).reset_index(drop=True)
    return df


def generate_customers():
    """Create customer demographic info."""
    rows = []
    for cid in range(1, N_CUSTOMERS + 1):
        signup_date = datetime(2021, 1, 1) + timedelta(days=int(np.random.uniform(0, 1000)))
        rows.append({
            "customer_id": cid,
            "age": int(np.clip(np.random.normal(32, 9), 16, 70)),
            "gender": np.random.choice(GENDERS, p=[0.48, 0.48, 0.04]),
            "city": np.random.choice(CITIES),
            "signup_date": signup_date.date(),
        })
    return pd.DataFrame(rows)


def generate_transactions(customers, products):
    """Create transaction (order) history linking customers and products."""
    rows = []
    # Give some customers a few "favorite" categories to make patterns learnable
    cust_pref = {
        cid: np.random.choice(list(CATEGORIES.keys()), size=np.random.randint(1, 3), replace=False)
        for cid in customers["customer_id"]
    }

    start_date = datetime(2022, 1, 1)
    end_date = datetime(2023, 12, 31)
    date_range_days = (end_date - start_date).days

    for tid in range(1, N_TRANSACTIONS + 1):
        cid = np.random.choice(customers["customer_id"])
        prefs = cust_pref[cid]
        # 70% chance the purchase comes from a preferred category
        if np.random.rand() < 0.7:
            cat = np.random.choice(prefs)
            candidate_products = products[products["category"] == cat]
        else:
            candidate_products = products
        prod = candidate_products.sample(1).iloc[0]

        purchase_date = start_date + timedelta(days=int(np.random.uniform(0, date_range_days)))
        quantity = np.random.randint(1, 5)
        # rating only given ~55% of the time (realistic: not everyone reviews)
        gave_rating = np.random.rand() < 0.55
        rating = int(np.clip(np.random.normal(prod["avg_rating"], 0.8), 1, 5)) if gave_rating else np.nan
        # "purchased" target used for purchase-prediction model:
        # marks whether the customer completed checkout (vs abandoned cart)
        purchased = np.random.choice([1, 0], p=[0.82, 0.18])

        rows.append({
            "transaction_id": tid,
            "customer_id": cid,
            "product_id": prod["product_id"],
            "category": prod["category"],
            "price": prod["price"],
            "quantity": quantity,
            "purchase_date": purchase_date.date(),
            "rating": rating,
            "purchased": purchased,
        })
    return pd.DataFrame(rows)


def inject_messiness(transactions, customers):
    """Add realistic 'dirty data' issues so the Data Cleaning notebook has real work to do."""
    tx = transactions.copy()
    cust = customers.copy()

    # 1. Duplicate rows
    dup_rows = tx.sample(frac=0.01, random_state=1)
    tx = pd.concat([tx, dup_rows], ignore_index=True)

    # 2. Missing values in price and quantity
    miss_idx = tx.sample(frac=0.02, random_state=2).index
    tx.loc[miss_idx, "price"] = np.nan
    miss_idx2 = tx.sample(frac=0.01, random_state=3).index
    tx.loc[miss_idx2, "quantity"] = np.nan

    # 3. Inconsistent text casing in category
    inconsistent_idx = tx.sample(frac=0.05, random_state=4).index
    tx.loc[inconsistent_idx, "category"] = tx.loc[inconsistent_idx, "category"].str.upper()

    # 4. Outlier prices (data entry errors)
    outlier_idx = tx.sample(frac=0.002, random_state=5).index
    tx.loc[outlier_idx, "price"] = tx.loc[outlier_idx, "price"] * 100

    # 5. Missing customer age
    miss_age_idx = cust.sample(frac=0.03, random_state=6).index
    cust.loc[miss_age_idx, "age"] = np.nan

    return tx, cust


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "raw")
    os.makedirs(out_dir, exist_ok=True)

    products = generate_products()
    customers = generate_customers()
    transactions = generate_transactions(customers, products)
    transactions, customers = inject_messiness(transactions, customers)

    products.to_csv(os.path.join(out_dir, "products.csv"), index=False)
    customers.to_csv(os.path.join(out_dir, "customers.csv"), index=False)
    transactions.to_csv(os.path.join(out_dir, "transactions.csv"), index=False)

    print(f"products: {products.shape}")
    print(f"customers: {customers.shape}")
    print(f"transactions: {transactions.shape}")
    print("Saved to", out_dir)


if __name__ == "__main__":
    main()
