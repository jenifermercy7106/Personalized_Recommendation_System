"""
run_day1.py — Day 1: ML Foundations
Runs data cleaning, EDA, feature engineering, and trains the baseline
Logistic Regression model. Produces images/ and a metrics report.
Usage: python run_day1.py  (run from day1_ml_foundations/)
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))

import pandas as pd
from src.data_cleaning import load_raw_data, clean_transactions
from src.feature_engineering import build_customer_features, add_transaction_features
from src import eda
from src.baseline_model import prepare_data, train_baseline, evaluate

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
IMG_DIR = os.path.join(os.path.dirname(__file__), "images")
os.makedirs(IMG_DIR, exist_ok=True)


def savefig(fig, name):
    path = os.path.join(IMG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved figure: {path}")


def main():
    transactions, customers, products = load_raw_data(RAW_DIR)
    transactions_clean = clean_transactions(transactions)
    transactions_fe = add_transaction_features(transactions_clean)

    # EDA
    eda.plot_price_distribution(products, savefig)
    eda.plot_category_countplot(transactions_clean, savefig)
    eda.plot_age_distribution(customers, savefig)
    eda.plot_correlation_heatmap(transactions_fe, ["price", "quantity", "total_value", "day_of_week", "month"], savefig)

    # Baseline model
    X, y, le, cols = prepare_data(transactions_fe)
    model, scaler, X_train, X_test, y_train, y_test = train_baseline(X, y)
    metrics, cm, roc, report = evaluate(model, X_test, y_test)

    print("\n=== Day 1 Baseline (Logistic Regression) Metrics ===")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    print("\n" + report)

    with open(os.path.join(os.path.dirname(__file__), "metrics_summary.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("\nDay 1 complete. See images/ for EDA plots and metrics_summary.json for results.")


if __name__ == "__main__":
    main()
