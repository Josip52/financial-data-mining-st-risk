"""
Stage 6.1-6.3: explainability checks, model feature importance, and SHAP.
"""
import argparse
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
RESULT_DIR = PROJECT_ROOT / "outputs" / "results"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"

X_INPUT = PROCESSED_DIR / "feature_matrix_X_with_finbert.npz"
Y_INPUT = PROCESSED_DIR / "feature_labels_y.csv"
FEATURE_NAMES_INPUT = PROCESSED_DIR / "feature_names_with_finbert.csv"
MODEL_INPUT = MODEL_DIR / "best_model_with_finbert.pkl"
MODEL_COMPARISON_INPUT = RESULT_DIR / "model_comparison_with_finbert.csv"

ENV_CHECK_OUTPUT = LOG_DIR / "stage6_explainability_environment_check.csv"
FEATURE_IMPORTANCE_OUTPUT = RESULT_DIR / "stage6_feature_importance_with_finbert.csv"
GROUP_IMPORTANCE_OUTPUT = RESULT_DIR / "stage6_feature_group_importance.csv"
SHAP_IMPORTANCE_OUTPUT = RESULT_DIR / "stage6_shap_importance.csv"
SUMMARY_OUTPUT = RESULT_DIR / "stage6_explainability_summary.csv"
TOP_FEATURE_FIGURE = FIGURE_DIR / "stage6_top_feature_importance.png"
GROUP_FIGURE = FIGURE_DIR / "stage6_feature_group_importance.png"
SHAP_FIGURE = FIGURE_DIR / "stage6_shap_summary.png"


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def write_environment_check() -> tuple[bool, str]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    checks = []

    def add(check_item: str, status: str, detail: str) -> None:
        checks.append(
            {
                "check_item": check_item,
                "status": status,
                "detail": detail,
                "checked_at": now_text(),
            }
        )

    add(str(X_INPUT.relative_to(PROJECT_ROOT)), "pass" if X_INPUT.exists() else "fail", "exists" if X_INPUT.exists() else "missing")

    if FEATURE_NAMES_INPUT.exists():
        feature_df = pd.read_csv(FEATURE_NAMES_INPUT)
        status = "pass" if len(feature_df) == 345 else "fail"
        add(str(FEATURE_NAMES_INPUT.relative_to(PROJECT_ROOT)), status, f"rows={len(feature_df)}")
    else:
        add(str(FEATURE_NAMES_INPUT.relative_to(PROJECT_ROOT)), "fail", "missing")

    if Y_INPUT.exists():
        y_rows = sum(1 for _ in Y_INPUT.open("r", encoding="utf-8-sig")) - 1
        status = "pass" if y_rows == 32628 else "fail"
        add(str(Y_INPUT.relative_to(PROJECT_ROOT)), status, f"rows={y_rows}")
    else:
        add(str(Y_INPUT.relative_to(PROJECT_ROOT)), "fail", "missing")

    add(str(MODEL_INPUT.relative_to(PROJECT_ROOT)), "pass" if MODEL_INPUT.exists() else "fail", "exists" if MODEL_INPUT.exists() else "missing")
    add(
        str(MODEL_COMPARISON_INPUT.relative_to(PROJECT_ROOT)),
        "pass" if MODEL_COMPARISON_INPUT.exists() else "fail",
        "exists" if MODEL_COMPARISON_INPUT.exists() else "missing",
    )

    shap_ok = False
    shap_detail = ""
    try:
        import shap  # noqa: F401

        shap_ok = True
        shap_detail = f"version={getattr(shap, '__version__', 'unknown')}"
    except Exception as exc:  # pragma: no cover - environment dependent
        shap_detail = f"{type(exc).__name__}: {exc}"
    add("import shap", "pass" if shap_ok else "fail", shap_detail)

    pd.DataFrame(checks).to_csv(ENV_CHECK_OUTPUT, index=False, encoding="utf-8-sig")
    return shap_ok, shap_detail


def model_score(model, x_part):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x_part)[:, 1]
    return model.decision_function(x_part)


def get_importance(model, x_subset, method: str) -> np.ndarray:
    if hasattr(model, "feature_importances_"):
        return np.asarray(model.feature_importances_, dtype=float)
    if hasattr(model, "coef_"):
        coef = np.abs(np.asarray(model.coef_[0], dtype=float))
        if sparse.issparse(x_subset):
            mean = np.asarray(x_subset.mean(axis=0)).ravel()
            mean_square = np.asarray(x_subset.multiply(x_subset).mean(axis=0)).ravel()
            std = np.sqrt(np.maximum(mean_square - mean * mean, 0.0))
        else:
            std = np.asarray(x_subset).std(axis=0)
        return coef * std
    raise ValueError(f"Unsupported model for importance: {type(model)}")


def plot_bar(df: pd.DataFrame, output: Path, title: str, x_col: str, y_col: str, top_n: int = 20) -> None:
    fig_df = df.head(top_n).iloc[::-1]
    plt.figure(figsize=(10, max(5, 0.35 * len(fig_df))))
    plt.barh(fig_df[y_col].astype(str), fig_df[x_col], color="#2f6f73")
    plt.title(title)
    plt.xlabel(x_col)
    plt.tight_layout()
    plt.savefig(output, dpi=200)
    plt.close()


def run_feature_importance(model_package: dict, x, feature_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_name in [
        "financial_model",
        "fused_model_without_finbert",
        "fused_model_with_finbert",
        "finbert_only_model",
    ]:
        spec = model_package["models"].get(model_name)
        if not spec:
            continue
        model = spec["model"]
        columns = list(spec["columns"])
        names = list(spec["feature_names"])
        groups = feature_df.iloc[columns]["feature_group"].tolist()
        x_part = x[:, columns]
        method = "feature_importances_" if hasattr(model, "feature_importances_") else "abs_coef_times_feature_std"
        importance = get_importance(model, x_part, method)
        total = float(np.sum(importance))
        for rank, order_idx in enumerate(np.argsort(-importance), start=1):
            value = float(importance[order_idx])
            rows.append(
                {
                    "model": model_name,
                    "feature_name": names[order_idx],
                    "feature_group": groups[order_idx],
                    "importance": value,
                    "importance_share": value / total if total else np.nan,
                    "rank": rank,
                    "method": method,
                }
            )
    importance_df = pd.DataFrame(rows)
    importance_df.to_csv(FEATURE_IMPORTANCE_OUTPUT, index=False, encoding="utf-8-sig")

    group_df = (
        importance_df.groupby(["model", "feature_group", "method"], as_index=False)
        .agg(group_importance=("importance", "sum"), feature_count=("feature_name", "count"))
        .sort_values(["model", "group_importance"], ascending=[True, False])
    )
    totals = group_df.groupby("model")["group_importance"].transform("sum")
    group_df["group_importance_share"] = np.where(totals > 0, group_df["group_importance"] / totals, np.nan)
    group_df["rank"] = group_df.groupby("model")["group_importance"].rank(method="first", ascending=False).astype(int)
    group_df.to_csv(GROUP_IMPORTANCE_OUTPUT, index=False, encoding="utf-8-sig")

    top_fused = importance_df.loc[importance_df["model"] == "fused_model_with_finbert"].sort_values("importance", ascending=False)
    plot_bar(top_fused, TOP_FEATURE_FIGURE, "Top Feature Importance: fused_model_with_finbert", "importance", "feature_name", top_n=25)

    group_plot = group_df.loc[group_df["model"] == "fused_model_with_finbert"].sort_values("group_importance", ascending=False)
    plot_bar(group_plot, GROUP_FIGURE, "Feature Group Importance: fused_model_with_finbert", "group_importance", "feature_group", top_n=10)
    return importance_df


def run_shap(model_package: dict, x, y_df: pd.DataFrame, sample_size: int) -> str:
    import shap

    spec = model_package["models"]["fused_model_with_finbert"]
    model = spec["model"]
    columns = list(spec["columns"])
    names = list(spec["feature_names"])
    test_idx = y_df.index[y_df["label_year"].astype(int) == 2024].to_numpy()
    if len(test_idx) == 0:
        test_idx = y_df.index[y_df["label_year"].astype(int) == y_df["label_year"].astype(int).max()].to_numpy()
    rng = np.random.default_rng(42)
    if len(test_idx) > sample_size:
        test_idx = np.sort(rng.choice(test_idx, size=sample_size, replace=False))
    x_sample_sparse = x[test_idx][:, columns]
    x_sample = x_sample_sparse.toarray() if sparse.issparse(x_sample_sparse) else np.asarray(x_sample_sparse)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(x_sample)
    if isinstance(shap_values, list):
        class_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    elif getattr(shap_values, "ndim", 0) == 3:
        class_values = shap_values[:, :, 1]
    else:
        class_values = shap_values

    mean_abs = np.abs(class_values).mean(axis=0)
    shap_df = pd.DataFrame(
        {
            "feature_name": names,
            "mean_abs_shap": mean_abs,
            "sample_rows": len(test_idx),
            "model": "fused_model_with_finbert",
        }
    ).sort_values("mean_abs_shap", ascending=False)
    shap_df["rank"] = np.arange(1, len(shap_df) + 1)
    shap_df.to_csv(SHAP_IMPORTANCE_OUTPUT, index=False, encoding="utf-8-sig")

    shap.summary_plot(class_values, x_sample, feature_names=names, show=False, max_display=25)
    plt.tight_layout()
    plt.savefig(SHAP_FIGURE, dpi=200, bbox_inches="tight")
    plt.close()
    return f"shap_success; sample_rows={len(test_idx)}; shap_version={getattr(shap, '__version__', 'unknown')}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shap-sample-size", type=int, default=500)
    args = parser.parse_args()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    shap_ok, shap_detail = write_environment_check()

    x = sparse.load_npz(X_INPUT)
    y_df = pd.read_csv(Y_INPUT, dtype={"stock_code": str})
    feature_df = pd.read_csv(FEATURE_NAMES_INPUT)
    model_package = joblib.load(MODEL_INPUT)

    run_feature_importance(model_package, x, feature_df)

    if not shap_ok:
        raise RuntimeError(
            "shap is not available. Install it with: D:/Anaconda3/python.exe -m pip install shap"
        )

    shap_status = run_shap(model_package, x, y_df, args.shap_sample_size)
    pd.DataFrame(
        [
            {
                "item": "shap",
                "status": shap_status,
                "detail": shap_detail,
                "created_at": now_text(),
            },
            {
                "item": "feature_importance",
                "status": "success",
                "detail": "model-native importances and coefficient-based importances generated",
                "created_at": now_text(),
            },
        ]
    ).to_csv(SUMMARY_OUTPUT, index=False, encoding="utf-8-sig")
    print(shap_status)
    print(f"Saved {FEATURE_IMPORTANCE_OUTPUT.relative_to(PROJECT_ROOT)}")
    print(f"Saved {SHAP_IMPORTANCE_OUTPUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
