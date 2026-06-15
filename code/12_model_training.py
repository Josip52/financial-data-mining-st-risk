"""
Stage 4.3: train financial, text, and fused ST prediction models.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULT_DIR = PROJECT_ROOT / "outputs" / "results"
MODEL_DIR = PROJECT_ROOT / "models"

X_NPZ_INPUT = PROCESSED_DIR / "feature_matrix_X.npz"
Y_INPUT = PROCESSED_DIR / "feature_labels_y.csv"
FEATURE_NAMES_INPUT = PROCESSED_DIR / "feature_names.csv"
MODEL_COMPARISON_OUTPUT = RESULT_DIR / "model_comparison.csv"
FEATURE_IMPORTANCE_OUTPUT = RESULT_DIR / "feature_importance.csv"
BEST_MODEL_OUTPUT = MODEL_DIR / "best_model.pkl"


def safe_auc(y_true, score, kind: str) -> float:
    if len(np.unique(y_true)) < 2:
        return np.nan
    return roc_auc_score(y_true, score) if kind == "roc" else average_precision_score(y_true, score)


def evaluate(y_true, pred, score) -> dict:
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": safe_auc(y_true, score, "roc"),
        "pr_auc": safe_auc(y_true, score, "pr"),
    }


def score_model(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    x = sparse.load_npz(X_NPZ_INPUT)
    y_df = pd.read_csv(Y_INPUT, dtype={"stock_code": str})
    features = pd.read_csv(FEATURE_NAMES_INPUT)
    names = features["feature_name"].tolist()
    groups = features["feature_group"].tolist()
    if args.max_samples:
        x = x[: args.max_samples]
        y_df = y_df.head(args.max_samples).copy()

    y = y_df["is_st"].astype(int).to_numpy()
    years = y_df["label_year"].astype(int).to_numpy()
    train_idx = np.where((years >= 2019) & (years <= 2022))[0]
    val_idx = np.where(years == 2023)[0]
    test_idx = np.where(years == 2024)[0]
    if len(test_idx) == 0:
        test_idx = val_idx

    financial_cols = [i for i, g in enumerate(groups) if g == "financial"]
    text_cols = [i for i, g in enumerate(groups) if g in {"risk_dict", "tfidf"}]
    all_cols = list(range(x.shape[1]))
    specs = [
        ("financial_model", financial_cols, LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear")),
        ("text_model", text_cols, LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear")),
        ("fused_model", all_cols, RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=3, n_jobs=-1, random_state=42, class_weight="balanced_subsample")),
    ]

    rows = []
    fitted = {}
    for model_name, cols, model in specs:
        if not cols:
            continue
        x_train = x[train_idx][:, cols]
        x_test = x[test_idx][:, cols]
        model.fit(x_train, y[train_idx])
        pred = model.predict(x_test)
        score = score_model(model, x_test)
        metrics = evaluate(y[test_idx], pred, score)
        rows.append(
            {
                "model": model_name,
                "train_rows": len(train_idx),
                "test_rows": len(test_idx),
                "train_positive": int(y[train_idx].sum()),
                "test_positive": int(y[test_idx].sum()),
                **metrics,
            }
        )
        fitted[model_name] = {"model": model, "columns": cols, "feature_names": [names[i] for i in cols]}

    comparison = pd.DataFrame(rows).sort_values(["f1", "pr_auc"], ascending=False)
    comparison.to_csv(MODEL_COMPARISON_OUTPUT, index=False, encoding="utf-8-sig")
    best_name = comparison.iloc[0]["model"]
    best = fitted[best_name]
    joblib.dump({"best_model_name": best_name, "models": fitted, "feature_names": names, "groups": groups}, BEST_MODEL_OUTPUT)

    fused = fitted.get("fused_model")
    if fused and hasattr(fused["model"], "feature_importances_"):
        imp = pd.DataFrame({"feature_name": fused["feature_names"], "importance": fused["model"].feature_importances_})
        imp = imp.sort_values("importance", ascending=False)
        imp.to_csv(FEATURE_IMPORTANCE_OUTPUT, index=False, encoding="utf-8-sig")
    print(f"Saved model comparison. best={best_name}")


if __name__ == "__main__":
    main()
