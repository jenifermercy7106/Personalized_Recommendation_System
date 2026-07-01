"""
run_day2.py — Day 2: Ensembles & Hyperparameter Tuning
Trains RF (tuned via RandomizedSearchCV), XGBoost, LightGBM; compares them;
saves the best model + Streamlit app assets.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))

from src.ensemble_model import (
    prepare_data, split, tune_random_forest, train_xgboost, train_lightgbm,
    evaluate, save_model, HAS_XGB, HAS_LGBM
)
from src.plots import plot_confusion_matrix, plot_roc_curve, plot_feature_importance, plot_model_comparison

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "day1_ml_foundations"))
from src.data_cleaning import load_raw_data, clean_transactions
from src.feature_engineering import add_transaction_features

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
IMG_DIR = os.path.join(os.path.dirname(__file__), "images")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def savefig(fig, name):
    path = os.path.join(IMG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved figure: {path}")


def main():
    transactions, customers, products = load_raw_data(RAW_DIR)
    transactions_clean = clean_transactions(transactions)
    transactions_fe = add_transaction_features(transactions_clean)

    X, y, le, feature_cols = prepare_data(transactions_fe)
    X_train, X_test, y_train, y_test = split(X, y)

    print("Tuning Random Forest with RandomizedSearchCV...")
    rf_best, best_params, best_cv_score = tune_random_forest(X_train, y_train)
    print(f"Best RF params: {best_params}")
    print(f"Best CV F1: {best_cv_score:.4f}")

    rf_metrics, rf_cm, rf_roc = evaluate(rf_best, X_test, y_test)
    results = {"RandomForest (tuned)": rf_metrics["f1_score"]}

    best_model, best_name, best_metrics = rf_best, "RandomForest (tuned)", rf_metrics

    if HAS_XGB:
        xgb_model = train_xgboost(X_train, y_train)
        xgb_metrics, xgb_cm, xgb_roc = evaluate(xgb_model, X_test, y_test)
        results["XGBoost"] = xgb_metrics["f1_score"]
        if xgb_metrics["f1_score"] > best_metrics["f1_score"]:
            best_model, best_name, best_metrics = xgb_model, "XGBoost", xgb_metrics

    if HAS_LGBM:
        lgbm_model = train_lightgbm(X_train, y_train)
        lgbm_metrics, lgbm_cm, lgbm_roc = evaluate(lgbm_model, X_test, y_test)
        results["LightGBM"] = lgbm_metrics["f1_score"]
        if lgbm_metrics["f1_score"] > best_metrics["f1_score"]:
            best_model, best_name, best_metrics = lgbm_model, "LightGBM", lgbm_metrics

    print(f"\nBest model: {best_name}")
    for k, v in best_metrics.items():
        print(f"{k}: {v:.4f}")

    _, best_cm, best_roc = evaluate(best_model, X_test, y_test)
    plot_confusion_matrix(best_cm, savefig)
    plot_roc_curve(best_roc, best_metrics["roc_auc"], savefig)
    if hasattr(best_model, "feature_importances_"):
        plot_feature_importance(best_model, feature_cols, savefig)
    plot_model_comparison(results, savefig)

    save_model(best_model, os.path.join(MODEL_DIR, "best_ensemble_model.pkl"))
    save_model(le, os.path.join(MODEL_DIR, "category_label_encoder.pkl"))

    with open(os.path.join(os.path.dirname(__file__), "metrics_summary.json"), "w") as f:
        json.dump({"best_model": best_name, "metrics": best_metrics, "comparison": results, "best_rf_params": best_params}, f, indent=2)

    print("\nDay 2 complete.")


if __name__ == "__main__":
    main()
