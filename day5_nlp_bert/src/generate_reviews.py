"""
generate_reviews.py
--------------------
Generates a synthetic customer-reviews dataset (product_id, review_text,
sentiment label) for Day 5's NLP pipeline, since the original PS-027
tabular data has no review text. Sentiment labels are generated from
templated phrases so the classification task is genuinely learnable
(not random noise) — this is clearly a synthetic stand-in, not real
customer text.
"""
import random
import pandas as pd
import os

POSITIVE_TEMPLATES = [
    "Absolutely love this {p}, exceeded my expectations!",
    "Great quality {p}, will definitely buy again.",
    "This {p} works perfectly and arrived quickly.",
    "Amazing value for money, highly recommend this {p}.",
    "Best {p} I've purchased this year, super satisfied.",
]
NEGATIVE_TEMPLATES = [
    "Very disappointed with this {p}, stopped working after a week.",
    "Poor quality {p}, not worth the price at all.",
    "The {p} arrived damaged and customer service was unhelpful.",
    "Would not recommend this {p}, complete waste of money.",
    "Terrible experience, the {p} broke almost immediately.",
]
NEUTRAL_TEMPLATES = [
    "The {p} is okay, does what it's supposed to do.",
    "Average {p}, nothing special but not bad either.",
    "It's a decent {p} for the price, met basic expectations.",
    "The {p} works fine, though delivery took longer than expected.",
]

PRODUCT_WORDS = ["product", "item", "gadget", "device", "purchase", "order"]


def generate_reviews(products: pd.DataFrame, n_reviews=1500, seed=42):
    random.seed(seed)
    rows = []
    for _ in range(n_reviews):
        product = products.sample(1).iloc[0]
        sentiment = random.choices(["positive", "negative", "neutral"], weights=[0.45, 0.30, 0.25])[0]
        templates = {"positive": POSITIVE_TEMPLATES, "negative": NEGATIVE_TEMPLATES, "neutral": NEUTRAL_TEMPLATES}[sentiment]
        text = random.choice(templates).format(p=random.choice(PRODUCT_WORDS))
        rows.append({
            "product_id": product["product_id"],
            "category": product["category"],
            "review_text": text,
            "sentiment": sentiment,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    products = pd.read_csv(os.path.join(base, "data", "raw", "products.csv"))
    reviews = generate_reviews(products)
    out_path = os.path.join(base, "data", "reviews", "customer_reviews.csv")
    reviews.to_csv(out_path, index=False)
    print(f"Generated {len(reviews)} reviews -> {out_path}")
    print(reviews["sentiment"].value_counts())
