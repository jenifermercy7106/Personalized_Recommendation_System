"""
generate_slm_dataset.py
------------------------
Builds an instruction-tuning dataset for the Day 6 SLM: pairs of
(product attributes) -> (generated product description), so the SLM
learns to write personalized product descriptions from structured data —
directly matching PS-027's SLM level deliverable ("generate personalized
product descriptions, highlight key features").
"""
import pandas as pd
import json
import os
import random


def build_instruction_pairs(products: pd.DataFrame, n=500, seed=42):
    random.seed(seed)
    rows = []
    sample = products.sample(min(n, len(products)), random_state=seed)
    for _, p in sample.iterrows():
        prompt = (
            f"Write a short, appealing product description for the following item:\n"
            f"Name: {p['product_name']}\nCategory: {p['category']} > {p['sub_category']}\n"
            f"Brand: {p['brand']}\nPrice: ${p['price']:.2f}\nRating: {p['avg_rating']}/5\n"
        )
        rating_phrase = "highly rated by customers" if p["avg_rating"] >= 4.0 else (
            "a solid choice for everyday use" if p["avg_rating"] >= 3.0 else "a budget-friendly option"
        )
        completion = (
            f"Discover the {p['product_name']} by {p['brand']} — a top pick in our {p['sub_category']} "
            f"lineup, {rating_phrase}. Priced at ${p['price']:.2f}, it offers great value for anyone "
            f"shopping in the {p['category']} category."
        )
        rows.append({"prompt": prompt, "completion": completion})
    return rows


if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    products = pd.read_csv(os.path.join(base, "data", "raw", "products.csv"))
    pairs = build_instruction_pairs(products)
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "slm_instructions.jsonl")
    with open(out_path, "w") as f:
        for row in pairs:
            f.write(json.dumps(row) + "\n")
    print(f"Generated {len(pairs)} instruction pairs -> {out_path}")
