"""
nlp_pipeline.py
----------------
Day 5 Deliverable: Full NLP pipeline — text preprocessing, TF-IDF baseline
classifier (works fully offline), and BERT fine-tuning (requires
`transformers`, `torch`, and internet access to download bert-base-uncased
weights the first time).
"""
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def train_tfidf_baseline(reviews: pd.DataFrame):
    """TF-IDF + Logistic Regression baseline — the 'stage-wise comparison'
    point of reference against which BERT is measured (per Day 5 deliverable)."""
    df = reviews.copy()
    df["clean_text"] = df["review_text"].apply(preprocess_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["sentiment"], test_size=0.2, random_state=42, stratify=df["sentiment"]
    )
    vectorizer = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
    }
    report = classification_report(y_test, y_pred)
    return model, vectorizer, metrics, report, (X_test, y_test, y_pred)


def finetune_bert(reviews: pd.DataFrame, model_name="bert-base-uncased", epochs=3):
    """
    BERT fine-tuning for complaint/review sentiment classification.
    Requires: pip install transformers torch datasets
    Requires internet access to download the pretrained BERT weights.
    """
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
    from sklearn.preprocessing import LabelEncoder
    import torch
    from torch.utils.data import Dataset

    df = reviews.copy()
    le = LabelEncoder()
    df["label"] = le.fit_transform(df["sentiment"])

    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    class ReviewDataset(Dataset):
        def __init__(self, texts, labels):
            self.encodings = tokenizer(list(texts), truncation=True, padding=True, max_length=64)
            self.labels = list(labels)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
            item["labels"] = torch.tensor(self.labels[idx])
            return item

    train_ds = ReviewDataset(train_df["review_text"], train_df["label"])
    test_ds = ReviewDataset(test_df["review_text"], test_df["label"])

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=len(le.classes_))

    args = TrainingArguments(
        output_dir="./bert_output", num_train_epochs=epochs, per_device_train_batch_size=16,
        per_device_eval_batch_size=16, eval_strategy="epoch", logging_steps=10, save_strategy="no",
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=test_ds)
    trainer.train()
    eval_results = trainer.evaluate()
    return model, tokenizer, le, eval_results
