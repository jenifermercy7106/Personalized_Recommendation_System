"""
run_day5.py — Day 5: NLP Pipeline & BERT Fine-Tuning
Runs the TF-IDF baseline (fully offline). Attempts BERT fine-tuning if
`transformers`/`torch` are installed and internet is available for weight
download; otherwise reports the TF-IDF baseline as the Day 5 result and
explains what's needed to complete the BERT stage-wise comparison.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from src.nlp_pipeline import train_tfidf_baseline
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

BASE = os.path.dirname(os.path.abspath(__file__))
REVIEWS_PATH = os.path.join(BASE, "..", "data", "reviews", "customer_reviews.csv")
IMG_DIR = os.path.join(BASE, "images")
os.makedirs(IMG_DIR, exist_ok=True)


def main():
    if not os.path.exists(REVIEWS_PATH):
        from src.generate_reviews import generate_reviews
        products = pd.read_csv(os.path.join(BASE, "..", "data", "raw", "products.csv"))
        generate_reviews(products).to_csv(REVIEWS_PATH, index=False)

    reviews = pd.read_csv(REVIEWS_PATH)
    print(f"Loaded {len(reviews)} reviews")

    print("\n--- Stage 1: TF-IDF + Logistic Regression Baseline ---")
    model, vectorizer, tfidf_metrics, report, (X_test, y_test, y_pred) = train_tfidf_baseline(reviews)
    print(f"Accuracy: {tfidf_metrics['accuracy']:.4f} | F1 (macro): {tfidf_metrics['f1_macro']:.4f}")
    print(report)

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", ax=ax,
                xticklabels=sorted(y_test.unique()), yticklabels=sorted(y_test.unique()))
    ax.set_title("TF-IDF Baseline — Confusion Matrix")
    fig.savefig(os.path.join(IMG_DIR, "13_tfidf_confusion_matrix.png"), dpi=150, bbox_inches="tight")
    print(f"Saved figure: {os.path.join(IMG_DIR, '13_tfidf_confusion_matrix.png')}")

    results = {"tfidf_baseline": tfidf_metrics}

    print("\n--- Stage 2: BERT Fine-Tuning ---")
    try:
        from src.nlp_pipeline import finetune_bert
        model, tokenizer, le, eval_results = finetune_bert(reviews, epochs=2)
        results["bert_finetuned"] = eval_results
        print("BERT fine-tuning complete:", eval_results)
    except ImportError:
        print("Skipped: `transformers`/`torch` not installed. Run `pip install transformers torch` to enable this stage.")
    except Exception as e:
        print(f"Skipped (likely no internet access to download bert-base-uncased weights): {e}")
        print("This is expected in offline environments. The TF-IDF baseline above stands as the Day 5 result.")

    with open(os.path.join(BASE, "metrics_summary.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    print("\nDay 5 complete.")


if __name__ == "__main__":
    main()
