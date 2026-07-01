import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def plot_confusion_matrix(cm, save_fn, name="06_confusion_matrix.png"):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — Tuned Model")
    save_fn(fig, name)
    plt.close(fig)


def plot_roc_curve(roc, auc, save_fn, name="07_roc_curve.png"):
    fpr, tpr = roc
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}", color="#4C72B0")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    save_fn(fig, name)
    plt.close(fig)


def plot_feature_importance(model, feature_names, save_fn, name="08_feature_importance.png"):
    importances = model.feature_importances_
    order = np.argsort(importances)[::-1]
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x=importances[order], y=np.array(feature_names)[order], ax=ax, color="#55A868")
    ax.set_title("Feature Importance")
    save_fn(fig, name)
    plt.close(fig)


def plot_model_comparison(results: dict, save_fn, name="09_model_comparison.png"):
    """results = {'RandomForest (tuned)': f1, 'XGBoost': f1, 'LightGBM': f1}"""
    fig, ax = plt.subplots(figsize=(6, 4))
    names = list(results.keys())
    scores = list(results.values())
    sns.barplot(x=scores, y=names, ax=ax, color="#8172B2")
    ax.set_xlabel("F1 Score")
    ax.set_title("Ensemble Model Comparison (Day 2)")
    save_fn(fig, name)
    plt.close(fig)
