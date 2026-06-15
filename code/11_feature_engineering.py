"""
Stage 4.2: build financial, risk-dictionary, and TF-IDF features.
"""
import argparse
import pickle
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULT_DIR = PROJECT_ROOT / "outputs" / "results"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
MODEL_DIR = PROJECT_ROOT / "models"

PANEL_INPUT = PROCESSED_DIR / "cleaned_modeling_panel.csv"
X_CSV_OUTPUT = PROCESSED_DIR / "feature_matrix_X.csv"
X_NPZ_OUTPUT = PROCESSED_DIR / "feature_matrix_X.npz"
Y_OUTPUT = PROCESSED_DIR / "feature_labels_y.csv"
FEATURE_NAMES_OUTPUT = PROCESSED_DIR / "feature_names.csv"
META_OUTPUT = PROCESSED_DIR / "feature_matrix_metadata.csv"
SUMMARY_OUTPUT = RESULT_DIR / "feature_engineering_summary.csv"
VECTORIZER_OUTPUT = MODEL_DIR / "tfidf_vectorizer.pkl"
PREPROCESSOR_OUTPUT = MODEL_DIR / "feature_preprocessor.pkl"

RISK_DICT = {
    "going_concern": ["持续经营", "无法持续经营", "经营困难", "资不抵债"],
    "uncertainty": ["重大不确定性", "不确定性", "重大风险", "或有事项"],
    "delisting_risk": ["退市风险", "终止上市", "退市整理", "面值退市"],
    "special_treatment": ["特别处理", "风险警示", "*ST", "ST"],
    "impairment": ["资产减值", "计提减值", "减值准备", "商誉减值"],
    "investigation": ["立案调查", "被调查", "行政处罚", "违规"],
    "audit_opinion": ["无法表示意见", "保留意见", "否定意见", "非标准审计意见"],
    "liquidity": ["流动性风险", "债务逾期", "无法偿还", "资金紧张"],
}


def safe_div(numer: pd.Series, denom: pd.Series) -> pd.Series:
    denom = denom.replace({0: np.nan})
    return numer / denom


def pick_col(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    for col in candidates:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def read_text(path: str, max_chars: int) -> str:
    if not isinstance(path, str) or not path:
        return ""
    p = Path(path)
    try:
        if not p.exists():
            return ""
        return p.read_text(encoding="utf-8", errors="ignore")[:max_chars]
    except OSError:
        return ""


def log_progress(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def read_texts_with_progress(paths: list[str], max_chars: int, workers: int, progress_every: int) -> list[str]:
    total = len(paths)
    texts: list[str] = []
    if workers == 1:
        for i, path in enumerate(paths, start=1):
            texts.append(read_text(path, max_chars))
            if i == 1 or i % progress_every == 0 or i == total:
                log_progress(f"read_texts {i}/{total}")
        return texts

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for i, text in enumerate(executor.map(lambda p: read_text(p, max_chars), paths), start=1):
            texts.append(text)
            if i == 1 or i % progress_every == 0 or i == total:
                log_progress(f"read_texts {i}/{total}")
    return texts


def build_financial_features(panel: pd.DataFrame) -> pd.DataFrame:
    total_assets = pick_col(panel, ["balance_sheet__资产-总资产", "income_statement__资产-总资产"])
    total_liab = pick_col(panel, ["balance_sheet__负债-总负债", "income_statement__负债-总负债"])
    equity = pick_col(panel, ["balance_sheet__股东权益合计", "income_statement__股东权益合计"])
    cash = pick_col(panel, ["balance_sheet__资产-货币资金", "income_statement__资产-货币资金"])
    recv = pick_col(panel, ["balance_sheet__资产-应收账款", "income_statement__资产-应收账款"])
    inventory = pick_col(panel, ["balance_sheet__资产-存货", "income_statement__资产-存货"])
    revenue = pick_col(panel, ["income_statement__营业总收入", "balance_sheet__营业总收入"])
    revenue_growth = pick_col(panel, ["income_statement__营业总收入同比", "balance_sheet__营业总收入同比"])
    net_profit = pick_col(panel, ["income_statement__净利润", "balance_sheet__净利润"])
    net_profit_growth = pick_col(panel, ["income_statement__净利润同比", "balance_sheet__净利润同比"])
    operating_cost = pick_col(panel, ["income_statement__营业总支出-营业支出", "balance_sheet__营业总支出-营业支出"])
    current_cf = pick_col(panel, ["cash_flow_statement__经营性现金流-现金流量净额"])
    finance_expense = pick_col(panel, ["income_statement__营业总支出-财务费用"])
    admin_expense = pick_col(panel, ["income_statement__营业总支出-管理费用"])
    selling_expense = pick_col(panel, ["income_statement__营业总支出-销售费用"])

    features = pd.DataFrame(index=panel.index)
    features["fin_roe"] = safe_div(net_profit, equity)
    features["fin_roa"] = safe_div(net_profit, total_assets)
    features["fin_debt_asset_ratio"] = safe_div(total_liab, total_assets)
    features["fin_equity_ratio"] = safe_div(equity, total_assets)
    features["fin_cash_asset_ratio"] = safe_div(cash, total_assets)
    features["fin_receivable_asset_ratio"] = safe_div(recv, total_assets)
    features["fin_inventory_asset_ratio"] = safe_div(inventory, total_assets)
    features["fin_quick_ratio_proxy"] = safe_div(cash + recv, total_liab)
    features["fin_current_ratio_proxy"] = safe_div(cash + recv + inventory, total_liab)
    features["fin_gross_margin"] = safe_div(revenue - operating_cost, revenue)
    features["fin_net_margin"] = safe_div(net_profit, revenue)
    features["fin_revenue_growth"] = revenue_growth / 100.0
    features["fin_net_profit_growth"] = net_profit_growth / 100.0
    features["fin_ocf_to_revenue"] = safe_div(current_cf, revenue)
    features["fin_ocf_to_assets"] = safe_div(current_cf, total_assets)
    features["fin_expense_ratio"] = safe_div(finance_expense + admin_expense + selling_expense, revenue)
    return features.replace([np.inf, -np.inf], np.nan)


def build_risk_features(texts: list[str]) -> pd.DataFrame:
    rows = []
    for text in texts:
        length = max(len(text), 1)
        row = {"risk_text_length": len(text)}
        total_count = 0
        for category, words in RISK_DICT.items():
            count = sum(len(re.findall(re.escape(word), text, flags=re.IGNORECASE)) for word in words)
            row[f"risk_{category}_count"] = count
            row[f"risk_{category}_per_10k"] = count * 10000.0 / length
            total_count += count
        row["risk_total_count"] = total_count
        row["risk_total_per_10k"] = total_count * 10000.0 / length
        rows.append(row)
    return pd.DataFrame(rows)


def write_feature_csv_if_reasonable(matrix, names: list[str], index_frame: pd.DataFrame, output: Path, force: bool) -> None:
    cells = matrix.shape[0] * matrix.shape[1]
    if not force and cells > 40_000_000:
        pd.DataFrame(
            {
                "note": [
                    "Dense CSV skipped because the sparse feature matrix is too large.",
                    f"rows={matrix.shape[0]}, columns={matrix.shape[1]}, cells={cells}",
                    f"use {X_NPZ_OUTPUT.name} with feature_names.csv instead",
                ]
            }
        ).to_csv(output, index=False, encoding="utf-8-sig")
        return
    arr = matrix.toarray() if sparse.issparse(matrix) else matrix
    out = pd.concat([index_frame.reset_index(drop=True), pd.DataFrame(arr, columns=names)], axis=1)
    out.to_csv(output, index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-text-chars", type=int, default=80000)
    parser.add_argument("--max-features", type=int, default=1000)
    parser.add_argument("--text-workers", type=int, default=8)
    parser.add_argument("--ngram-max", type=int, default=3)
    parser.add_argument("--progress-every", type=int, default=1000)
    parser.add_argument("--write-dense-csv", action="store_true")
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    panel = pd.read_csv(PANEL_INPUT, dtype={"stock_code": str})
    panel["label_year"] = pd.to_numeric(panel["label_year"], errors="coerce").astype(int)
    panel["feature_year"] = pd.to_numeric(panel["feature_year"], errors="coerce").astype(int)
    if args.max_samples:
        panel = panel.sort_values(["label_year", "stock_code"]).head(args.max_samples).copy()
    log_progress(f"loaded panel rows={len(panel)}")

    index_frame = panel[["stock_code", "stock_name", "label_year", "feature_year"]].copy()
    y = index_frame.copy()
    y["is_st"] = pd.to_numeric(panel["is_st"], errors="coerce").fillna(0).astype(int)
    y.to_csv(Y_OUTPUT, index=False, encoding="utf-8-sig")

    financial = build_financial_features(panel)
    financial = financial.clip(lower=financial.quantile(0.01), upper=financial.quantile(0.99), axis=1)
    log_progress(f"built financial features cols={financial.shape[1]}")

    text_paths = panel.get("text_path", pd.Series("", index=panel.index)).fillna("").tolist()
    workers = max(1, int(args.text_workers))
    texts = read_texts_with_progress(text_paths, args.max_text_chars, workers, max(1, args.progress_every))
    log_progress("building risk dictionary features")
    risk = build_risk_features(texts)

    numeric = pd.concat([financial, risk], axis=1)
    numeric_names = numeric.columns.tolist()
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    numeric_scaled = scaler.fit_transform(imputer.fit_transform(numeric))

    log_progress(
        f"fitting tfidf max_features={args.max_features} ngram_range=(2,{args.ngram_max}) docs={len(texts)}"
    )
    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, args.ngram_max),
        min_df=3,
        max_df=0.95,
        max_features=args.max_features,
    )
    tfidf = vectorizer.fit_transform(texts)
    log_progress(f"built tfidf shape={tfidf.shape}")
    tfidf_names = [f"tfidf_{name}" for name in vectorizer.get_feature_names_out()]

    matrix = sparse.hstack([sparse.csr_matrix(numeric_scaled), tfidf], format="csr")
    feature_names = numeric_names + tfidf_names

    sparse.save_npz(X_NPZ_OUTPUT, matrix)
    log_progress(f"saved sparse matrix {X_NPZ_OUTPUT}")
    write_feature_csv_if_reasonable(matrix, feature_names, index_frame, X_CSV_OUTPUT, args.write_dense_csv or bool(args.max_samples))
    pd.DataFrame(
        [{"feature_name": name, "feature_group": "financial" if name.startswith("fin_") else "risk_dict" if name.startswith("risk_") else "tfidf"} for name in feature_names]
    ).to_csv(FEATURE_NAMES_OUTPUT, index=False, encoding="utf-8-sig")
    pd.concat([index_frame, pd.DataFrame({"row_id": range(len(index_frame))})], axis=1).to_csv(META_OUTPUT, index=False, encoding="utf-8-sig")
    joblib.dump(vectorizer, VECTORIZER_OUTPUT)
    with PREPROCESSOR_OUTPUT.open("wb") as f:
        pickle.dump({"imputer": imputer, "scaler": scaler, "numeric_names": numeric_names}, f)

    summary_rows = []
    for group, names in {
        "financial": [c for c in feature_names if c.startswith("fin_")],
        "risk_dict": [c for c in feature_names if c.startswith("risk_")],
        "tfidf": tfidf_names,
    }.items():
        miss = float(numeric[names].isna().mean().mean()) if group != "tfidf" and names else 0.0
        summary_rows.append({"feature_group": group, "n_features": len(names), "mean_missing_rate": miss})
    pd.DataFrame(summary_rows).to_csv(SUMMARY_OUTPUT, index=False, encoding="utf-8-sig")
    print(f"Saved features rows={matrix.shape[0]} cols={matrix.shape[1]} tfidf={len(tfidf_names)}")


if __name__ == "__main__":
    main()
