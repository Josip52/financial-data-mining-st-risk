"""
Stage 4.1: clean the base modeling panel and match annual-report text files.

This script only reads outputs from earlier stages and writes new stage-4
artifacts. It keeps unmatched text samples instead of dropping them.
"""
import argparse
import re
from datetime import datetime
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
RESULT_DIR = PROJECT_ROOT / "outputs" / "results"

DEFAULT_TEXT_DIR = Path("G:/我的云端硬盘/金融数据挖掘/年报文本")

BASE_INPUT = PROCESSED_DIR / "modeling_dataset_base.csv"
STOCK_INPUT = PROCESSED_DIR / "stock_universe_clean.csv"
TEXT_STATUS_INPUT = PROCESSED_DIR / "annual_report_text_extract_status.csv"

PANEL_OUTPUT = PROCESSED_DIR / "cleaned_modeling_panel.csv"
FILTER_LOG_OUTPUT = LOG_DIR / "sample_filter_log.csv"
SUMMARY_OUTPUT = RESULT_DIR / "sample_construction_summary.csv"


def normalize_code(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip().split(".")[0]
    return text.zfill(6) if text else ""


def parse_announcement_id(value: str) -> str:
    match = re.search(r"announcementId=(\d+)", str(value))
    return match.group(1) if match else ""


def is_financial_by_name(name: str) -> bool:
    text = str(name)
    keywords = [
        "银行",
        "证券",
        "保险",
        "信托",
        "期货",
        "基金",
        "金融",
        "财富",
        "担保",
        "租赁",
        "资产管理",
    ]
    return any(word in text for word in keywords)


def add_log(logs: list[dict], step: str, before: int, after: int, note: str = "") -> None:
    logs.append(
        {
            "run_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "step": step,
            "rows_before": before,
            "rows_after": after,
            "rows_removed": before - after,
            "note": note,
        }
    )


def stratified_debug_sample(panel: pd.DataFrame, max_samples: int) -> pd.DataFrame:
    if max_samples >= len(panel):
        return panel
    pieces = []
    years = sorted(panel["label_year"].dropna().unique().tolist())
    per_year = max(1, max_samples // max(len(years), 1))
    for year in years:
        year_df = panel[panel["label_year"] == year].sort_values(["is_st", "stock_code"], ascending=[False, True])
        positives = year_df[year_df["is_st"].astype(int) == 1].head(max(1, per_year // 3))
        negatives = year_df[year_df["is_st"].astype(int) == 0].head(max(1, per_year - len(positives)))
        pieces.append(pd.concat([positives, negatives], ignore_index=True))
    sampled = pd.concat(pieces, ignore_index=True).drop_duplicates(["stock_code", "label_year"])
    if len(sampled) < max_samples:
        remaining = panel.drop(sampled.index, errors="ignore").sort_values(["label_year", "stock_code"])
        sampled = pd.concat([sampled, remaining.head(max_samples - len(sampled))], ignore_index=True)
    return sampled.head(max_samples).sort_values(["label_year", "stock_code"]).reset_index(drop=True)


def build_text_index(text_dir: Path, check_files: bool = False) -> pd.DataFrame:
    status = pd.read_csv(TEXT_STATUS_INPUT, dtype={"stock_code": str})
    status["stock_code"] = status["stock_code"].map(normalize_code)
    status["report_year"] = pd.to_numeric(status["report_year"], errors="coerce").astype("Int64")
    status["announcement_id"] = status["announcement_url"].map(parse_announcement_id)
    status["text_path"] = status.apply(
        lambda r: str(text_dir / f"{r['stock_code']}_{r['report_year']}_{r['announcement_id']}.txt"),
        axis=1,
    )
    if check_files:
        status["text_file_exists"] = status["text_path"].map(lambda p: Path(p).exists())
    else:
        status["text_file_exists"] = status["status"].astype(str).eq("extracted")
    status = status.sort_values(["stock_code", "report_year", "announcement_date", "text_file_exists"])
    status = status.drop_duplicates(["stock_code", "report_year"], keep="last")
    return status[
        [
            "stock_code",
            "report_year",
            "announcement_title",
            "announcement_date",
            "announcement_url",
            "announcement_id",
            "text_path",
            "text_file_exists",
            "text_length",
        ]
    ].rename(columns={"report_year": "feature_year", "text_length": "status_text_length"})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--text-dir", type=Path, default=DEFAULT_TEXT_DIR)
    parser.add_argument("--check-text-files", action="store_true")
    args = parser.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    logs: list[dict] = []
    panel = pd.read_csv(BASE_INPUT, dtype={"stock_code": str})
    panel["stock_code"] = panel["stock_code"].map(normalize_code)
    panel["label_year"] = pd.to_numeric(panel["label_year"], errors="coerce").astype("Int64")
    panel["feature_year"] = pd.to_numeric(panel["feature_year"], errors="coerce").astype("Int64")
    add_log(logs, "load_base_modeling_dataset", 0, len(panel), str(BASE_INPUT))

    stock = pd.read_csv(STOCK_INPUT, dtype={"stock_code": str})
    stock["stock_code"] = stock["stock_code"].map(normalize_code)
    keep_cols = [c for c in ["stock_code", "is_financial_name_rule", "is_model_universe"] if c in stock.columns]
    panel = panel.merge(stock[keep_cols].drop_duplicates("stock_code"), on="stock_code", how="left")

    before = len(panel)
    if "is_financial_name_rule" in panel.columns:
        financial_mask = panel["is_financial_name_rule"].fillna(0).astype(str).isin(["1", "True", "true"])
        note = "used stock_universe_clean.is_financial_name_rule"
    else:
        financial_mask = panel["stock_name"].map(is_financial_by_name)
        note = "industry column missing; used conservative stock_name keyword rule"
    panel = panel[~financial_mask].copy()
    add_log(logs, "exclude_financial_companies", before, len(panel), note)

    text_index = build_text_index(args.text_dir, args.check_text_files)
    before = len(panel)
    panel = panel.merge(text_index, on=["stock_code", "feature_year"], how="left")
    panel["has_report_text"] = panel["text_file_exists"].fillna(False).astype(bool).astype(int)
    add_log(
        logs,
        "match_annual_report_text_by_stock_code_feature_year",
        before,
        len(panel),
        f"matched_rows={int(panel['has_report_text'].sum())}; unmatched_rows={int((panel['has_report_text'] == 0).sum())}",
    )

    if args.max_samples:
        before = len(panel)
        panel = stratified_debug_sample(panel, args.max_samples)
        add_log(logs, "max_samples_debug_limit", before, len(panel), f"max_samples={args.max_samples}")

    panel.to_csv(PANEL_OUTPUT, index=False, encoding="utf-8-sig")
    pd.DataFrame(logs).to_csv(FILTER_LOG_OUTPUT, index=False, encoding="utf-8-sig")

    summary = pd.DataFrame(
        [
            {"metric": "rows", "value": len(panel)},
            {"metric": "companies", "value": panel["stock_code"].nunique()},
            {"metric": "label_year_min", "value": int(panel["label_year"].min())},
            {"metric": "label_year_max", "value": int(panel["label_year"].max())},
            {"metric": "st_rows", "value": int(panel["is_st"].sum())},
            {"metric": "matched_text_rows", "value": int(panel["has_report_text"].sum())},
            {"metric": "unmatched_text_rows", "value": int((panel["has_report_text"] == 0).sum())},
            {"metric": "text_dir", "value": str(args.text_dir)},
        ]
    )
    summary.to_csv(SUMMARY_OUTPUT, index=False, encoding="utf-8-sig")
    print(f"Saved {PANEL_OUTPUT} rows={len(panel)} matched_text={int(panel['has_report_text'].sum())}")


if __name__ == "__main__":
    main()
