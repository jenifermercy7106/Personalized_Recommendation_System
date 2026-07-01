"""
run_day4.py — Day 4: LSTM + Attention Demand Forecasting
Requires: torch (pip install torch)
Trains a per-category LSTM+Attention forecaster on daily demand,
compares against a naive baseline (previous-day value), and plots results.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "day1_ml_foundations"))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from src.data_cleaning import load_raw_data, clean_transactions
from src.build_timeseries import build_daily_demand, make_windows
from src.lstm_attention import AttentionLSTM

BASE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE, "..", "data", "raw")
IMG_DIR = os.path.join(BASE, "images")
MODEL_DIR = os.path.join(BASE, "models")
WINDOW = 14


def naive_baseline_rmse(series):
    preds = series[:-1]
    actual = series[1:]
    return float(np.sqrt(np.mean((np.array(preds) - np.array(actual)) ** 2)))


def train_for_category(daily_demand: pd.DataFrame, category: str):
    series = daily_demand[daily_demand["category"] == category].sort_values("date")["units_sold"].values.astype(float)
    if len(series) < WINDOW + 10:
        return None

    mean, std = series.mean(), series.std() + 1e-6
    series_norm = (series - mean) / std

    X, y = make_windows(series_norm, window=WINDOW, horizon=1)
    X = torch.tensor(np.array(X), dtype=torch.float32).unsqueeze(-1)
    y = torch.tensor(np.array(y), dtype=torch.float32)

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = AttentionLSTM(hidden_size=32)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = nn.MSELoss()

    for epoch in range(60):
        model.train()
        optimizer.zero_grad()
        out = model(X_train)
        loss = criterion(out, y_train)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        preds = model(X_test).squeeze().numpy()
    actual = y_test.squeeze().numpy()
    rmse = float(np.sqrt(np.mean((preds - actual) ** 2))) * std
    mae = float(np.mean(np.abs(preds - actual))) * std

    naive_rmse = naive_baseline_rmse(series[split + WINDOW:])

    return {
        "model": model, "rmse": rmse, "mae": mae, "naive_rmse": naive_rmse,
        "preds": preds * std + mean, "actual": actual * std + mean,
    }


def main():
    transactions, customers, products = load_raw_data(RAW_DIR)
    transactions_clean = clean_transactions(transactions)
    daily_demand = build_daily_demand(transactions_clean)

    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    results_summary = {}
    categories = daily_demand["category"].unique()

    fig, axes = plt.subplots(len(categories), 1, figsize=(9, 3 * len(categories)))
    if len(categories) == 1:
        axes = [axes]

    for i, category in enumerate(categories):
        result = train_for_category(daily_demand, category)
        if result is None:
            print(f"Skipping {category}: not enough data")
            continue
        print(f"{category}: LSTM+Attn RMSE={result['rmse']:.2f} | Naive baseline RMSE={result['naive_rmse']:.2f}")
        results_summary[category] = {"lstm_rmse": result["rmse"], "lstm_mae": result["mae"], "naive_rmse": result["naive_rmse"]}
        axes[i].plot(result["actual"], label="Actual")
        axes[i].plot(result["preds"], label="LSTM+Attn Forecast")
        axes[i].set_title(f"{category} — Demand Forecast")
        axes[i].legend()
        torch.save(result["model"].state_dict(), os.path.join(MODEL_DIR, f"lstm_{category}.pt"))

    fig.tight_layout()
    fig.savefig(os.path.join(IMG_DIR, "12_lstm_forecast_comparison.png"), dpi=150)
    print(f"Saved figure: {os.path.join(IMG_DIR, '12_lstm_forecast_comparison.png')}")

    with open(os.path.join(BASE, "metrics_summary.json"), "w") as f:
        json.dump(results_summary, f, indent=2)

    print("\nDay 4 complete.")


if __name__ == "__main__":
    main()
