import argparse
import re
import time
import traceback
from datetime import datetime

import akshare as ak
import pandas as pd

from config import (
    LABEL_YEARS,
    LOG_DIR,
    PROCESSED_DIR,
    RAW_CNINFO_DIR,
    RESULT_DIR,
    RISK_WARNING_END_DATE,
    RISK_WARNING_START_DATE,
    ensure_directories,
)


RISK_EVIDENCE_PATTERN = re.compile(
    r"风险警示|退市风险|其他风险|特别处理|实施ST|实施\*ST|撤销.*风险警示|被实施|股票简称.*ST|终止上市|退市"
)


def normalize_code(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().split(".")[0].zfill(6)


def normalize_name(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).replace(" ", "").replace("Ａ", "A").strip()


def safe_call(func, *args, retries=3, sleep_seconds=2, **kwargs):
    errors = []
    for attempt in range(1, retries + 1):
        try:
            return func(*args, **kwargs), ""
        except Exception as exc:
            errors.append(f"attempt {attempt}: {type(exc).__name__}: {exc}")
            if attempt < retries:
                time.sleep(sleep_seconds)
    return None, " | ".join(errors)


def load_companies(limit: int):
    path = PROCESSED_DIR / "batch_company_universe.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; run code/02_batch_data_cleaning.py first.")
    df = pd.read_csv(path, dtype={"stock_code": str})
    df["stock_code"] = df["stock_code"].map(normalize_code)
    df["stock_name"] = df["stock_name"].map(normalize_name)
    df = df.drop_duplicates(subset=["stock_code"]).sort_values("stock_code")
    if limit > 0:
        df = df.head(limit)
    return df.reset_index(drop=True)


def fetch_risk_announcements(companies: pd.DataFrame, sleep_seconds: float):
    all_records = []
    errors = []
    checkpoint_path = PROCESSED_DIR / "risk_warning_announcements_batch.csv"
    error_path = LOG_DIR / "risk_warning_announcements_batch_errors.csv"

    for idx, company in companies.iterrows():
        stock_code = company["stock_code"]
        stock_name = company["stock_name"]
        df, error = safe_call(
            ak.stock_zh_a_disclosure_report_cninfo,
            symbol=stock_code,
            market="沪深京",
            category="特别处理和退市",
            start_date=RISK_WARNING_START_DATE,
            end_date=RISK_WARNING_END_DATE,
            retries=3,
            sleep_seconds=2,
        )
        if error:
            if "None of [Index" not in error:
                errors.append(
                    {
                        "stock_code": stock_code,
                        "stock_name": stock_name,
                        "step": "risk_warning_announcements",
                        "error": error,
                    }
                )
        elif df is not None and not df.empty:
            raw_path = RAW_CNINFO_DIR / f"risk_warning_{stock_code}.csv"
            df.to_csv(raw_path, index=False, encoding="utf-8-sig")
            for _, row in df.iterrows():
                row_dict = row.to_dict()
                all_records.append(
                    {
                        "stock_code": normalize_code(row_dict.get("代码", stock_code)),
                        "stock_name": normalize_name(row_dict.get("简称", stock_name)),
                        "announcement_title": str(row_dict.get("公告标题", "")),
                        "announcement_date": row_dict.get("公告时间", ""),
                        "announcement_url": row_dict.get("公告链接", ""),
                        "category": "特别处理和退市",
                        "source": "cninfo_via_akshare",
                    }
                )

        if idx % 20 == 0 or idx == len(companies) - 1:
            pd.DataFrame(all_records).to_csv(checkpoint_path, index=False, encoding="utf-8-sig")
            pd.DataFrame(errors).to_csv(error_path, index=False, encoding="utf-8-sig")
        if sleep_seconds:
            time.sleep(sleep_seconds)

    record_df = pd.DataFrame(all_records)
    error_df = pd.DataFrame(errors)
    record_df.to_csv(checkpoint_path, index=False, encoding="utf-8-sig")
    error_df.to_csv(error_path, index=False, encoding="utf-8-sig")
    return record_df, error_df


def build_labels(companies: pd.DataFrame, risk_announcements: pd.DataFrame):
    evidence_rows = []
    if not risk_announcements.empty:
        for _, row in risk_announcements.iterrows():
            title = str(row.get("announcement_title", ""))
            if not RISK_EVIDENCE_PATTERN.search(title):
                continue
            date_value = str(row.get("announcement_date", ""))
            year_match = re.search(r"(20\d{2})", date_value)
            if not year_match:
                continue
            label_year = int(year_match.group(1))
            if label_year not in LABEL_YEARS:
                continue
            evidence_rows.append(
                {
                    "stock_code": normalize_code(row["stock_code"]),
                    "stock_name": normalize_name(row["stock_name"]),
                    "label_year": label_year,
                    "label_source": "cninfo_special_treatment_announcement",
                    "evidence": title,
                    "evidence_date": date_value,
                    "evidence_url": row.get("announcement_url", ""),
                }
            )

    evidence = pd.DataFrame(evidence_rows)
    if evidence.empty:
        evidence = pd.DataFrame(
            columns=["stock_code", "stock_name", "label_year", "label_source", "evidence", "evidence_date", "evidence_url"]
        )
    evidence.to_csv(PROCESSED_DIR / "st_label_evidence.csv", index=False, encoding="utf-8-sig")

    label_rows = []
    for _, company in companies.iterrows():
        code = company["stock_code"]
        for label_year in LABEL_YEARS:
            matched = evidence[(evidence["stock_code"] == code) & (evidence["label_year"] == label_year)]
            label_rows.append(
                {
                    "stock_code": code,
                    "stock_name": company["stock_name"],
                    "feature_year": label_year - 1,
                    "label_year": label_year,
                    "is_st_next_year": int(not matched.empty),
                    "label_source": ";".join(sorted(matched["label_source"].unique())) if not matched.empty else "",
                    "evidence_count": len(matched),
                    "evidence": " || ".join(matched["evidence"].astype(str).head(3)) if not matched.empty else "",
                }
            )

    labels = pd.DataFrame(label_rows)
    labels.to_csv(PROCESSED_DIR / "st_label_yearly.csv", index=False, encoding="utf-8-sig")
    return labels, evidence


def main():
    parser = argparse.ArgumentParser(description="Build ST labels from CNINFO special-treatment announcements.")
    parser.add_argument("--limit", type=int, default=0, help="0 means all companies in batch_company_universe.csv.")
    parser.add_argument("--sleep", type=float, default=0.1)
    args = parser.parse_args()

    ensure_directories()
    run_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    companies = load_companies(args.limit)
    risk, errors = fetch_risk_announcements(companies, args.sleep)
    labels, evidence = build_labels(companies, risk)

    summary = {
        "run_time": run_time,
        "company_rows": len(companies),
        "risk_announcement_rows": len(risk),
        "risk_announcement_companies": risk["stock_code"].nunique() if not risk.empty else 0,
        "st_label_rows": len(labels),
        "positive_st_label_rows": int(labels["is_st_next_year"].sum()) if not labels.empty else 0,
        "st_evidence_rows": len(evidence),
        "error_rows": len(errors),
    }
    pd.DataFrame([summary]).to_csv(RESULT_DIR / "st_label_summary.csv", index=False, encoding="utf-8-sig")
    print("ST label build finished.")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        ensure_directories()
        (LOG_DIR / "st_label_fatal_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
