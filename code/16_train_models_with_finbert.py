"""
Stage 5.6: train comparable models with sentiment features included.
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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULT_DIR = PROJECT_ROOT / "outputs" / "results"
MODEL_DIR = PROJECT_ROOT / "models"

X_INPUT = PROCESSED_DIR / "feature_matrix_X_with_finbert.npz"
Y_INPUT = PROCESSED_DIR / "feature_labels_y.csv"
FEATURE_NAMES_INPUT = PROCESSED_DIR / "feature_names_with_finbert.csv"

MODEL_COMPARISON_OUTPUT = RESULT_DIR / "model_comparison_with_finbert.csv"
ABLATION_OUTPUT = RESULT_DIR / "ablation_study_with_finbert.csv"
INCREMENTAL_OUTPUT = RESULT_DIR / "finbert_incremental_value.csv"
BEST_MODEL_OUTPUT = MODEL_DIR / "best_model_with_finbert.pkl"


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


def delta_row(base_name: str, new_name: str, comparison: pd.DataFrame) -> dict:
    base = comparison.loc[comparison["model"] == base_name].iloc[0]
    new = comparison.loc[comparison["model"] == new_name].iloc[0]
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    row = {"baseline_model": base_name, "with_finbert_model": new_name}
    for metric in metrics:
        row[f"{metric}_delta"] = float(new[metric] - base[metric])
    row["conclusion"] = "has incremental value" if row["f1_delta"] > 0 or row["pr_auc_delta"] > 0 else "no positive incremental value on F1/PR-AUC"
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    x = sparse.load_npz(X_INPUT)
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
    test_idx = np.where(years == 2024)[0]
    if len(test_idx) == 0:
        test_idx = np.where(years == years.max())[0]

    financial_cols = [i for i, g in enumerate(groups) if g == "financial"]
    text_cols = [i for i, g in enumerate(groups) if g in {"risk_dict", "tfidf"}]
    finbert_cols = [i for i, g in enumerate(groups) if g == "finbert_sentiment"]
    fused_without = financial_cols + text_cols
    all_cols = list(range(x.shape[1]))
    specs = [
        ("financial_model", financial_cols, LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear")),
        ("text_model_without_finbert", text_cols, LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear")),
        ("finbert_only_model", finbert_cols, LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear")),
        ("fused_model_without_finbert", fused_without, RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=3, n_jobs=-1, random_state=42, class_weight="balanced_subsample")),
        ("fused_model_with_finbert", all_cols, RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=3, n_jobs=-1, random_state=42, class_weight="balanced_subsample")),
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
    ablation = comparison.rename(columns={"model": "ablation_version"}).copy()
    ablation["description"] = ablation["ablation_version"].map(
        {
            "financial_model": "only financial ratios",
            "text_model_without_finbert": "risk dictionary + TF-IDF, without sentiment",
            "finbert_only_model": "sentiment features only",
            "fused_model_without_finbert": "financial ratios + risk dictionary + TF-IDF",
            "fused_model_with_finbert": "financial ratios + risk dictionary + TF-IDF + sentiment",
        }
    )
    ablation.to_csv(ABLATION_OUTPUT, index=False, encoding="utf-8-sig")
    incremental = pd.DataFrame(
        [
            delta_row("text_model_without_finbert", "finbert_only_model", comparison),
            delta_row("fused_model_without_finbert", "fused_model_with_finbert", comparison),
        ]
    )
    incremental.to_csv(INCREMENTAL_OUTPUT, index=False, encoding="utf-8-sig")

    best_name = comparison.iloc[0]["model"]
    joblib.dump({"best_model_name": best_name, "models": fitted, "feature_names": names, "groups": groups}, BEST_MODEL_OUTPUT)
    print(f"Saved model comparison with sentiment. best={best_name}")


if __name__ == "__main__":
    main()
