"""
run_day8.py — Day 8: quick CLI test of the RAG pipeline (no Streamlit needed).
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd
from src.rag_pipeline import ProductRAG

BASE = os.path.dirname(os.path.abspath(__file__))


def main():
    products = pd.read_csv(os.path.join(BASE, "..", "data", "raw", "products.csv"))
    reviews_path = os.path.join(BASE, "..", "data", "reviews", "customer_reviews.csv")
    reviews = pd.read_csv(reviews_path) if os.path.exists(reviews_path) else None

    rag = ProductRAG(products, reviews)
    test_queries = [
        "Do you have any highly rated home products?",
        "What electronics do you sell under $2000?",
        "Any negative reviews about blenders?",
    ]
    results = {}
    for q in test_queries:
        answer, retrieved = rag.generate_answer(q, top_k=3)
        print(f"\nQ: {q}\nA: {answer}")
        results[q] = {"answer": answer, "retrieved": retrieved}

    with open(os.path.join(BASE, "sample_outputs.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("\nDay 8 complete. See sample_outputs.json.")


if __name__ == "__main__":
    main()
