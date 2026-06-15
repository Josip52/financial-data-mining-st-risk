"""
Stage 6.4-6.6: threshold analysis and traceable case selection.
"""
import argparse
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import f1_score, precision_score, recall_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
RESULT_DIR = PROJECT_ROOT / "outputs" / "results"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"

X_INPUT = PROCESSED_DIR / "feature_matrix_X_with_finbert.npz"
Y_INPUT = PROCESSED_DIR / "feature_labels_y.csv"
FEATURE_NAMES_INPUT = PROCESSED_DIR / "feature_names_with_finbert.csv"
PANEL_INPUT = PROCESSED_DIR / "cleaned_modeling_panel.csv"
FINBERT_INPUT = PROCESSED_DIR / "finbert_sentiment_features.csv"
MODEL_INPUT = MODEL_DIR / "best_model_with_finbert.pkl"
FEATURE_IMPORTANCE_INPUT = RESULT_DIR / "stage6_feature_importance_with_finbert.csv"

THRESHOLD_OUTPUT = RESULT_DIR / "stage6_threshold_analysis.csv"
BEST_THRESHOLD_OUTPUT = RESULT_DIR / "stage6_best_thresholds.csv"
CASE_CANDIDATES_OUTPUT = RESULT_DIR / "stage6_case_candidates.csv"
SELECTED_CASES_OUTPUT = RESULT_DIR / "stage6_selected_cases.csv"
CASE_NOTES_OUTPUT = RESULT_DIR / "stage6_case_analysis_notes.md"
F1_FIGURE = FIGURE_DIR / "stage6_threshold_f1_curve.png"
PR_FIGURE = FIGURE_DIR / "stage6_precision_recall_tradeoff.png"

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


KEY_COLS = ["stock_code", "label_year", "feature_year"]


def score_model(model, x_part) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x_part)[:, 1]
    return model.decision_function(x_part)


def format_code(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text.zfill(6)


def load_inputs():
    x = sparse.load_npz(X_INPUT)
    y_df = pd.read_csv(Y_INPUT, dtype={"stock_code": str})
    y_df["stock_code"] = y_df["stock_code"].map(format_code)
    features = pd.read_csv(FEATURE_NAMES_INPUT)
    model_package = joblib.load(MODEL_INPUT)
    return x, y_df, features, model_package


def build_score_frame(x, y_df: pd.DataFrame, model_package: dict) -> pd.DataFrame:
    test_mask = y_df["label_year"].astype(int) == 2024
    if not test_mask.any():
        test_mask = y_df["label_year"].astype(int) == y_df["label_year"].astype(int).max()
    test_idx = np.where(test_mask.to_numpy())[0]
    out = y_df.loc[test_idx, KEY_COLS + ["stock_name", "is_st"]].copy()
    for model_name in ["financial_model", "fused_model_with_finbert"]:
        spec = model_package["models"][model_name]
        cols = list(spec["columns"])
        scores = score_model(spec["model"], x[test_idx][:, cols])
        out[f"{model_name}_score"] = scores
        out[f"{model_name}_pred_050"] = (scores >= 0.5).astype(int)
    out["score_delta_fused_minus_financial"] = out["fused_model_with_finbert_score"] - out["financial_model_score"]
    return out


def run_threshold_analysis(score_df: pd.DataFrame) -> pd.DataFrame:
    thresholds = np.round(np.arange(0.05, 1.0, 0.05), 2)
    rows = []
    y_true = score_df["is_st"].astype(int).to_numpy()
    for model_name in ["financial_model", "fused_model_with_finbert"]:
        scores = score_df[f"{model_name}_score"].to_numpy()
        for threshold in thresholds:
            pred = (scores >= threshold).astype(int)
            rows.append(
                {
                    "model": model_name,
                    "threshold": threshold,
                    "precision": precision_score(y_true, pred, zero_division=0),
                    "recall": recall_score(y_true, pred, zero_division=0),
                    "f1": f1_score(y_true, pred, zero_division=0),
                    "predicted_st_count": int(pred.sum()),
                    "true_st_count": int(y_true.sum()),
                    "test_rows": int(len(y_true)),
                }
            )
    threshold_df = pd.DataFrame(rows)
    threshold_df.to_csv(THRESHOLD_OUTPUT, index=False, encoding="utf-8-sig")

    best_rows = []
    for model_name, part in threshold_df.groupby("model"):
        best_f1 = part.sort_values(["f1", "precision", "recall"], ascending=False).iloc[0]
        recall_part = part.loc[part["recall"] >= 0.80]
        best_recall = recall_part.sort_values(["precision", "f1"], ascending=False).iloc[0] if len(recall_part) else None
        best_rows.append(
            {
                "model": model_name,
                "criterion": "max_f1",
                "threshold": best_f1["threshold"],
                "precision": best_f1["precision"],
                "recall": best_f1["recall"],
                "f1": best_f1["f1"],
                "predicted_st_count": best_f1["predicted_st_count"],
            }
        )
        if best_recall is not None:
            best_rows.append(
                {
                    "model": model_name,
                    "criterion": "best_precision_when_recall_ge_0.80",
                    "threshold": best_recall["threshold"],
                    "precision": best_recall["precision"],
                    "recall": best_recall["recall"],
                    "f1": best_recall["f1"],
                    "predicted_st_count": best_recall["predicted_st_count"],
                }
            )
    pd.DataFrame(best_rows).to_csv(BEST_THRESHOLD_OUTPUT, index=False, encoding="utf-8-sig")
    return threshold_df


def plot_thresholds(threshold_df: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    for model_name, part in threshold_df.groupby("model"):
        plt.plot(part["threshold"], part["f1"], marker="o", label=model_name)
    plt.xlabel("Threshold")
    plt.ylabel("F1")
    plt.title("F1 by Threshold on 2024 Test Set")
    plt.legend()
    plt.tight_layout()
    plt.savefig(F1_FIGURE, dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    for model_name, part in threshold_df.groupby("model"):
        plt.plot(part["recall"], part["precision"], marker="o", label=model_name)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Tradeoff by Threshold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PR_FIGURE, dpi=200)
    plt.close()


def merge_context(score_df: pd.DataFrame) -> pd.DataFrame:
    panel_cols = [
        "stock_code",
        "stock_name",
        "label_year",
        "feature_year",
        "evidence_type",
        "evidence_title",
        "evidence_date",
        "evidence_source",
        "announcement_title",
        "announcement_date",
        "announcement_url_y",
        "text_path",
        "text_file_exists",
        "has_report_text",
    ]
    panel = pd.read_csv(PANEL_INPUT, dtype={"stock_code": str}, usecols=lambda c: c in panel_cols)
    panel["stock_code"] = panel["stock_code"].map(format_code)
    finbert = pd.read_csv(FINBERT_INPUT, dtype={"stock_code": str})
    finbert["stock_code"] = finbert["stock_code"].map(format_code)
    context = score_df.merge(panel, on=KEY_COLS + ["stock_name"], how="left")
    context = context.merge(finbert, on=KEY_COLS + ["stock_name"], how="left")
    return context


def sparse_row_value(x, row_id: int, col: int) -> float:
    return float(x[row_id, col])


def build_signal_text(row_id: int, x, features: pd.DataFrame, model_package: dict) -> tuple[str, str]:
    feature_names = features["feature_name"].tolist()
    groups = features["feature_group"].tolist()
    if FEATURE_IMPORTANCE_INPUT.exists():
        imp = pd.read_csv(FEATURE_IMPORTANCE_INPUT)
        fin_top = imp.loc[
            (imp["model"] == "financial_model") & (imp["feature_group"] == "financial")
        ].sort_values("rank").head(5)["feature_name"].tolist()
    else:
        fin_top = [n for n, g in zip(feature_names, groups) if g == "financial"][:5]

    financial_parts = []
    for name in fin_top:
        col = feature_names.index(name)
        financial_parts.append(f"{name}={sparse_row_value(x, row_id, col):.4g}")

    risk_parts = []
    for col, (name, group) in enumerate(zip(feature_names, groups)):
        if group == "risk_dict":
            value = sparse_row_value(x, row_id, col)
            if value > 0:
                risk_parts.append((name, value))
    risk_parts = sorted(risk_parts, key=lambda item: item[1], reverse=True)[:6]
    risk_text = "; ".join(f"{name}={value:.4g}" for name, value in risk_parts) if risk_parts else "无显著风险词计数"
    return "; ".join(financial_parts), risk_text


def choose_cases(context: pd.DataFrame) -> pd.DataFrame:
    candidates = []

    def add_case(case_type: str, part: pd.DataFrame, sort_col: str, ascending: bool) -> None:
        if len(part) == 0:
            return
        chosen = part.sort_values(sort_col, ascending=ascending).iloc[0].copy()
        chosen["case_type"] = case_type
        candidates.append(chosen)

    add_case(
        "正确识别ST",
        context.loc[(context["is_st"] == 1) & (context["fused_model_with_finbert_score"] >= 0.5)],
        "fused_model_with_finbert_score",
        False,
    )
    add_case(
        "漏判ST",
        context.loc[context["is_st"] == 1],
        "fused_model_with_finbert_score",
        True,
    )
    add_case(
        "误报非ST",
        context.loc[(context["is_st"] == 0) & (context["fused_model_with_finbert_score"] >= 0.5)],
        "fused_model_with_finbert_score",
        False,
    )
    add_case(
        "文本/FinBERT增量信号",
        context.loc[
            (context["score_delta_fused_minus_financial"] > 0)
            & (context["financial_model_score"] < 0.5)
            & (context["finbert_text_available"].fillna(0) == 1)
        ],
        "score_delta_fused_minus_financial",
        False,
    )

    selected = pd.DataFrame(candidates).drop_duplicates(subset=KEY_COLS, keep="first")
    return selected


def build_cases(score_df: pd.DataFrame, x, y_df: pd.DataFrame, features: pd.DataFrame, model_package: dict) -> pd.DataFrame:
    context = merge_context(score_df)
    row_lookup = y_df.reset_index().rename(columns={"index": "row_id"})[KEY_COLS + ["row_id"]]
    context = context.merge(row_lookup, on=KEY_COLS, how="left")

    signal_rows = []
    for _, row in context.iterrows():
        if pd.isna(row["row_id"]):
            financial_signals, risk_terms = "", ""
        else:
            financial_signals, risk_terms = build_signal_text(int(row["row_id"]), x, features, model_package)
        signal_rows.append((financial_signals, risk_terms))
    context["key_financial_signals"] = [item[0] for item in signal_rows]
    context["top_risk_terms"] = [item[1] for item in signal_rows]
    context["label_evidence"] = context.apply(
        lambda r: " | ".join(
            str(v)
            for v in [r.get("evidence_type"), r.get("evidence_title"), r.get("evidence_date"), r.get("evidence_source")]
            if pd.notna(v) and str(v).strip()
        ),
        axis=1,
    )
    context["annual_report_title"] = context.get("announcement_title")
    context["annual_report_url"] = context.get("announcement_url_y")
    context["text_available"] = context.get("finbert_text_available").fillna(context.get("has_report_text")).fillna(0).astype(int)
    context["pred_label_at_050"] = context["fused_model_with_finbert_pred_050"].astype(int)

    context["case_type"] = ""
    context.to_csv(CASE_CANDIDATES_OUTPUT, index=False, encoding="utf-8-sig")

    selected = choose_cases(context)
    output_cols = [
        "case_type",
        "stock_code",
        "stock_name",
        "label_year",
        "feature_year",
        "true_label",
        "financial_model_score",
        "fused_model_with_finbert_score",
        "pred_label_at_050",
        "text_available",
        "finbert_negative_mean",
        "finbert_positive_mean",
        "finbert_sentiment_score_mean",
        "top_risk_terms",
        "key_financial_signals",
        "annual_report_title",
        "annual_report_url",
        "label_evidence",
    ]
    selected = selected.rename(columns={"is_st": "true_label"})
    selected[output_cols].to_csv(SELECTED_CASES_OUTPUT, index=False, encoding="utf-8-sig")
    return selected[output_cols]


def write_case_notes(selected: pd.DataFrame) -> None:
    lines = ["# 阶段六典型案例解释材料", ""]
    for _, row in selected.iterrows():
        lines.extend(
            [
                f"## {row['case_type']}：{row['stock_name']}（{format_code(row['stock_code'])}）",
                "",
                f"- 样本口径：特征年份 {int(row['feature_year'])}，标签年份 {int(row['label_year'])}，真实标签 is_st={int(row['true_label'])}。",
                f"- 模型概率：financial_model={row['financial_model_score']:.4f}，fused_model_with_finbert={row['fused_model_with_finbert_score']:.4f}，0.50 阈值预测={int(row['pred_label_at_050'])}。",
                f"- 关键财务信号：{row['key_financial_signals']}",
                f"- 文本/FinBERT 信号：text_available={int(row['text_available'])}，negative_mean={row.get('finbert_negative_mean', np.nan):.4f}，positive_mean={row.get('finbert_positive_mean', np.nan):.4f}，sentiment_score_mean={row.get('finbert_sentiment_score_mean', np.nan):.4f}；风险词：{row['top_risk_terms']}",
                f"- 年报公告：{row.get('annual_report_title', '')}；链接：{row.get('annual_report_url', '')}",
                f"- ST 标签证据：{row.get('label_evidence', '')}",
            ]
        )
        if row["case_type"] == "正确识别ST":
            explanation = "该案例中融合模型给出较高风险概率，财务指标和文本风险信号共同指向较高 ST 风险，适合作为模型可识别财务困境样本的例证。"
        elif row["case_type"] == "漏判ST":
            explanation = "该案例真实为 ST 但模型概率偏低，说明部分 ST 事件可能并未在上一年度财务或年报文本特征中充分提前暴露，论文中应将其作为模型边界说明。"
        elif row["case_type"] == "误报非ST":
            explanation = "该案例真实非 ST 但模型概率较高，可能反映财务或文本风险信号偏强但未转化为 ST 结果，适合用于说明高召回预警会带来误报成本。"
        else:
            explanation = "该案例中融合模型相对财务模型概率上升，说明文本或 FinBERT 情绪提供了有限增量信号；表述时应强调补充价值，而不是替代财务指标。"
        lines.extend(["", f"简短解释：{explanation}", ""])
    CASE_NOTES_OUTPUT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    x, y_df, features, model_package = load_inputs()
    score_df = build_score_frame(x, y_df, model_package)
    threshold_df = run_threshold_analysis(score_df)
    plot_thresholds(threshold_df)
    selected = build_cases(score_df, x, y_df, features, model_package)
    write_case_notes(selected)
    print(f"Saved {THRESHOLD_OUTPUT.relative_to(PROJECT_ROOT)}")
    print(f"Saved {SELECTED_CASES_OUTPUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
