"""
baseline_model.py
------------------
Day 1 Deliverable: baseline supervised ML pipeline predicting whether a
transaction converts to a purchase ("purchased" target), using Logistic
Regression as the interpretable baseline (per PS-027 ML Level FAQ: SVM,
Logistic Regression, Decision Trees are recommended baselines before
moving to ensembles in Day 2).
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, classification_report
)


def prepare_data(transactions_fe: pd.DataFrame):
    df = transactions_fe.copy()
    le = LabelEncoder()
    df["category_encoded"] = le.fit_transform(df["category"])
    feature_cols = ["price", "quantity", "total_value", "day_of_week", "month", "is_weekend", "category_encoded"]
    X = df[feature_cols].fillna(0)
    y = df["purchased"]
    return X, y, le, feature_cols


def train_baseline(X, y, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)
    model.fit(X_train_s, y_train)
    return model, scaler, X_train_s, X_test_s, y_train, y_test


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    report = classification_report(y_test, y_pred, zero_division=0)
    return metrics, cm, (fpr, tpr), report
