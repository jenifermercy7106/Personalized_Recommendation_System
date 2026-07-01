"""
run_day9.py — Day 9: Agentic AI capstone.
Runs the ShoppingAgent's perceive-reason-plan-act loop across a sample of
customers, demonstrates the human-in-the-loop safety gate, and exports an
autonomous decision log.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "day1_ml_foundations"))

import pandas as pd
from src.agent import ShoppingAgent
from src.data_cleaning import load_raw_data, clean_transactions
from src.feature_engineering import build_customer_features

BASE = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE, "..", "data", "raw")


def main():
    transactions, customers, products = load_raw_data(RAW_DIR)
    transactions_clean = clean_transactions(transactions)
    customer_features = build_customer_features(transactions_clean, customers)

    agent = ShoppingAgent(customer_features, products)

    sample_customers = customer_features["customer_id"].sample(5, random_state=42).tolist()
    results = []
    for cid in sample_customers:
        result = agent.run(cid)
        results.append(result)
        print(f"\nCustomer {cid}: intent={result['intent']} -> action={result['result']['action']} "
              f"[{result['result']['status']}]")

    agent.export_log(os.path.join(BASE, "action_log.json"))
    with open(os.path.join(BASE, "sample_run_results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    approved = sum(1 for r in results if r["result"]["status"] == "EXECUTED")
    pending = sum(1 for r in results if r["result"]["status"] == "PENDING_HUMAN_APPROVAL")
    print(f"\nSummary: {approved} actions auto-executed, {pending} flagged for human approval.")
    print("Day 9 complete. See action_log.json and sample_run_results.json.")


if __name__ == "__main__":
    main()
