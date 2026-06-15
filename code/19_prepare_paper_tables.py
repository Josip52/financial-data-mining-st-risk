"""
Stage 6.7: prepare paper-ready tables and artifact index.
"""
import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = PROJECT_ROOT / "outputs" / "results"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"

SAMPLE_TABLE = RESULT_DIR / "paper_table_sample_summary.csv"
MODEL_TABLE = RESULT_DIR / "paper_table_model_results.csv"
ABLATION_TABLE = RESULT_DIR / "paper_table_ablation_results.csv"
THRESHOLD_TABLE = RESULT_DIR / "paper_table_threshold_results.csv"
CASE_TABLE = RESULT_DIR / "paper_table_case_summary.csv"
ARTIFACT_INDEX = RESULT_DIR / "paper_artifact_index.csv"


def read_metric_csv(path: Path, metric_col: str = "metric", value_col: str = "value") -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["metric", "value", "source_file"])
    df = pd.read_csv(path)
    if metric_col in df.columns and value_col in df.columns:
        out = df[[metric_col, value_col]].rename(columns={metric_col: "metric", value_col: "value"})
    else:
        out = df.melt(var_name="metric", value_name="value")
    out["source_file"] = str(path.relative_to(PROJECT_ROOT))
    return out


def prepare_sample_summary() -> None:
    parts = [
        read_metric_csv(RESULT_DIR / "sample_construction_summary.csv"),
        read_metric_csv(RESULT_DIR / "finbert_feature_summary.csv"),
        read_metric_csv(RESULT_DIR / "finbert_merge_summary.csv"),
    ]
    feature_summary = pd.read_csv(RESULT_DIR / "feature_engineering_summary.csv")
    feature_part = feature_summary.copy()
    feature_part["metric"] = "feature_group_" + feature_part["feature_group"].astype(str) + "_n_features"
    feature_part["value"] = feature_part["n_features"]
    feature_part = feature_part[["metric", "value"]]
    feature_part["source_file"] = "outputs/results/feature_engineering_summary.csv"
    sample = pd.concat(parts + [feature_part], ignore_index=True)
    sample.to_csv(SAMPLE_TABLE, index=False, encoding="utf-8-sig")


def prepare_model_results() -> None:
    base = pd.read_csv(RESULT_DIR / "model_comparison.csv")
    base["experiment"] = "stage4_without_finbert"
    with_finbert = pd.read_csv(RESULT_DIR / "model_comparison_with_finbert.csv")
    with_finbert["experiment"] = "stage5_with_finbert"
    cols = ["experiment", "model", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "train_rows", "test_rows", "train_positive", "test_positive"]
    model_table = pd.concat([base[cols], with_finbert[cols]], ignore_index=True)
    model_table.to_csv(MODEL_TABLE, index=False, encoding="utf-8-sig")


def prepare_ablation_results() -> None:
    parts = []
    for path, experiment in [
        (RESULT_DIR / "ablation_study.csv", "stage4_without_finbert"),
        (RESULT_DIR / "ablation_study_with_finbert.csv", "stage5_with_finbert"),
        (RESULT_DIR / "finbert_incremental_value.csv", "finbert_incremental_value"),
    ]:
        if path.exists():
            df = pd.read_csv(path)
            df["experiment"] = experiment
            df["source_file"] = str(path.relative_to(PROJECT_ROOT))
            parts.append(df)
    pd.concat(parts, ignore_index=True, sort=False).to_csv(ABLATION_TABLE, index=False, encoding="utf-8-sig")


def prepare_threshold_results() -> None:
    best = pd.read_csv(RESULT_DIR / "stage6_best_thresholds.csv")
    best.to_csv(THRESHOLD_TABLE, index=False, encoding="utf-8-sig")


def prepare_case_summary() -> None:
    cases = pd.read_csv(RESULT_DIR / "stage6_selected_cases.csv", dtype={"stock_code": str})
    keep = [
        "case_type",
        "stock_code",
        "stock_name",
        "label_year",
        "feature_year",
        "true_label",
        "financial_model_score",
        "fused_model_with_finbert_score",
        "text_available",
        "top_risk_terms",
        "key_financial_signals",
        "annual_report_title",
        "annual_report_url",
        "label_evidence",
    ]
    cases[keep].to_csv(CASE_TABLE, index=False, encoding="utf-8-sig")


def prepare_artifact_index() -> None:
    artifacts = [
        ("table", "Sample summary", SAMPLE_TABLE, "Sample construction, feature, and FinBERT coverage summary.", "code/19_prepare_paper_tables.py", True),
        ("table", "Model results", MODEL_TABLE, "Stage 4 and Stage 5 model metrics on the 2024 test set.", "code/19_prepare_paper_tables.py", True),
        ("table", "Ablation results", ABLATION_TABLE, "Ablation and FinBERT incremental value results.", "code/19_prepare_paper_tables.py", True),
        ("table", "Threshold results", THRESHOLD_TABLE, "Best F1 threshold and high-recall threshold choices.", "code/19_prepare_paper_tables.py", True),
        ("table", "Case summary", CASE_TABLE, "Traceable selected cases for paper discussion.", "code/19_prepare_paper_tables.py", True),
        ("table", "Feature importance", RESULT_DIR / "stage6_feature_importance_with_finbert.csv", "Feature-level model importance from fitted models.", "code/17_model_explainability.py", True),
        ("table", "Feature group importance", RESULT_DIR / "stage6_feature_group_importance.csv", "Grouped feature importance for financial, risk dictionary, TF-IDF, and FinBERT features.", "code/17_model_explainability.py", True),
        ("table", "SHAP importance", RESULT_DIR / "stage6_shap_importance.csv", "Mean absolute SHAP importance on sampled 2024 test rows.", "code/17_model_explainability.py", True),
        ("figure", "Top feature importance", FIGURE_DIR / "stage6_top_feature_importance.png", "Top fused-model features by model-native importance.", "code/17_model_explainability.py", True),
        ("figure", "Feature group importance", FIGURE_DIR / "stage6_feature_group_importance.png", "Group-level importance for fused model.", "code/17_model_explainability.py", True),
        ("figure", "SHAP summary", FIGURE_DIR / "stage6_shap_summary.png", "SHAP beeswarm summary for fused model.", "code/17_model_explainability.py", True),
        ("figure", "Threshold F1 curve", FIGURE_DIR / "stage6_threshold_f1_curve.png", "F1 by threshold for financial and fused models.", "code/18_threshold_and_case_analysis.py", True),
        ("figure", "Precision-recall tradeoff", FIGURE_DIR / "stage6_precision_recall_tradeoff.png", "Precision-recall tradeoff under threshold changes.", "code/18_threshold_and_case_analysis.py", True),
        ("notes", "Case analysis notes", RESULT_DIR / "stage6_case_analysis_notes.md", "Narrative notes for selected cases.", "code/18_threshold_and_case_analysis.py", True),
    ]
    rows = []
    for artifact_type, name, path, description, source_script, ready in artifacts:
        rows.append(
            {
                "artifact_type": artifact_type,
                "artifact_name": name,
                "path": str(path.relative_to(PROJECT_ROOT)),
                "description": description,
                "source_script": source_script,
                "ready_for_paper": bool(ready and path.exists()),
            }
        )
    pd.DataFrame(rows).to_csv(ARTIFACT_INDEX, index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    prepare_sample_summary()
    prepare_model_results()
    prepare_ablation_results()
    prepare_threshold_results()
    prepare_case_summary()
    prepare_artifact_index()
    print(f"Saved {ARTIFACT_INDEX.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
