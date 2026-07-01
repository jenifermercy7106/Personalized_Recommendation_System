"""
ensemble_model.py
------------------
Day 2 Deliverable: Ensemble methods (Random Forest, XGBoost, LightGBM),
hyperparameter tuning (RandomizedSearchCV / Optuna), and comparison.
"""
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, classification_report
)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False


def prepare_data(transactions_fe: pd.DataFrame):
    df = transactions_fe.copy()
    le = LabelEncoder()
    df["category_encoded"] = le.fit_transform(df["category"])
    feature_cols = ["price", "quantity", "total_value", "day_of_week", "month", "is_weekend", "category_encoded"]
    X = df[feature_cols].fillna(0)
    y = df["purchased"]
    return X, y, le, feature_cols


def split(X, y, random_state=42):
    return train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=y)


def tune_random_forest(X_train, y_train, n_iter=15, random_state=42):
    """RandomizedSearchCV hyperparameter tuning for Random Forest (Day 2 requirement)."""
    param_dist = {
        "n_estimators": [100, 200, 300, 400],
        "max_depth": [5, 8, 10, 15, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", "log2"],
    }
    base = RandomForestClassifier(random_state=random_state, class_weight="balanced")
    search = RandomizedSearchCV(
        base, param_distributions=param_dist, n_iter=n_iter, cv=3,
        scoring="f1", random_state=random_state, n_jobs=-1
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_, search.best_score_


def train_xgboost(X_train, y_train, random_state=42):
    if not HAS_XGB:
        return None
    model = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        random_state=random_state, eval_metric="logloss",
        scale_pos_weight=(y_train == 0).sum() / max((y_train == 1).sum(), 1),
    )
    model.fit(X_train, y_train)
    return model


def train_lightgbm(X_train, y_train, random_state=42):
    if not HAS_LGBM:
        return None
    model = LGBMClassifier(n_estimators=200, max_depth=6, random_state=random_state, class_weight="balanced", verbose=-1)
    model.fit(X_train, y_train)
    return model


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
    return metrics, cm, (fpr, tpr)


def save_model(obj, path):
    joblib.dump(obj, path)
    print(f"Saved model: {path}")
