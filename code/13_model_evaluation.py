"""
Stage 4.4: final metrics, ablation table, and evaluation figures.
"""
import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULT_DIR = PROJECT_ROOT / "outputs" / "results"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
MODEL_DIR = PROJECT_ROOT / "models"

X_NPZ_INPUT = PROCESSED_DIR / "feature_matrix_X.npz"
Y_INPUT = PROCESSED_DIR / "feature_labels_y.csv"
BEST_MODEL_INPUT = MODEL_DIR / "best_model.pkl"
MODEL_COMPARISON_INPUT = RESULT_DIR / "model_comparison.csv"
FINAL_METRICS_OUTPUT = RESULT_DIR / "final_model_metrics.csv"
ABLATION_OUTPUT = RESULT_DIR / "ablation_study.csv"
CONFUSION_CSV_OUTPUT = RESULT_DIR / "confusion_matrix.csv"


def safe_auc(y_true, score, metric):
    if len(np.unique(y_true)) < 2:
        return np.nan
    return roc_auc_score(y_true, score) if metric == "roc" else average_precision_score(y_true, score)


def score_model(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)


def metric_row(name, split, y_true, pred, score):
    return {
        "model": name,
        "split": split,
        "rows": len(y_true),
        "positive": int(np.sum(y_true)),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": safe_auc(y_true, score, "roc"),
        "pr_auc": safe_auc(y_true, score, "pr"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    x = sparse.load_npz(X_NPZ_INPUT)
    y_df = pd.read_csv(Y_INPUT, dtype={"stock_code": str})
    if args.max_samples:
        x = x[: args.max_samples]
        y_df = y_df.head(args.max_samples).copy()

    y = y_df["is_st"].astype(int).to_numpy()
    years = y_df["label_year"].astype(int).to_numpy()
    bundle = joblib.load(BEST_MODEL_INPUT)
    best_name = bundle["best_model_name"]
    best = bundle["models"][best_name]

    rows = []
    for year in sorted(np.unique(years)):
        idx = np.where(years == year)[0]
        if len(idx) == 0:
            continue
        xx = x[idx][:, best["columns"]]
        pred = best["model"].predict(xx)
        score = score_model(best["model"], xx)
        split = "test" if year == 2024 else "validation" if year == 2023 else "train_period"
        rows.append(metric_row(best_name, f"{split}_{year}", y[idx], pred, score))

    test_idx = np.where(years == 2024)[0]
    if len(test_idx) == 0:
        test_idx = np.where(years == years.max())[0]
    xx_test = x[test_idx][:, best["columns"]]
    pred_test = best["model"].predict(xx_test)
    score_test = score_model(best["model"], xx_test)
    rows.append(metric_row(best_name, "final_test", y[test_idx], pred_test, score_test))
    pd.DataFrame(rows).to_csv(FINAL_METRICS_OUTPUT, index=False, encoding="utf-8-sig")

    cm = confusion_matrix(y[test_idx], pred_test, labels=[0, 1])
    pd.DataFrame(cm, index=["actual_0", "actual_1"], columns=["pred_0", "pred_1"]).to_csv(CONFUSION_CSV_OUTPUT, encoding="utf-8-sig")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["non_ST", "ST"])
    disp.plot(cmap="Blues", values_format="d")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "confusion_matrix.png", dpi=180)
    plt.close()

    if len(np.unique(y[test_idx])) > 1:
        RocCurveDisplay.from_predictions(y[test_idx], score_test)
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / "roc_curve.png", dpi=180)
        plt.close()
        PrecisionRecallDisplay.from_predictions(y[test_idx], score_test)
        plt.tight_layout()
        plt.savefig(FIGURE_DIR / "precision_recall_curve.png", dpi=180)
        plt.close()

    comparison = pd.read_csv(MODEL_COMPARISON_INPUT)
    ablation = comparison.rename(columns={"model": "ablation_version"}).copy()
    ablation["description"] = ablation["ablation_version"].map(
        {
            "financial_model": "only financial ratios",
            "text_model": "risk dictionary + TF-IDF, without financial ratios",
            "fused_model": "financial ratios + risk dictionary + TF-IDF",
        }
    )
    ablation.to_csv(ABLATION_OUTPUT, index=False, encoding="utf-8-sig")
    print(f"Saved final evaluation for {best_name}")


if __name__ == "__main__":
    main()
