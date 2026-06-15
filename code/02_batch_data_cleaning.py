import argparse
import re
import time
import traceback
from datetime import datetime
from pathlib import Path

import akshare as ak
import pandas as pd

from config import (
    BATCH_REPORT_END_DATE,
    BATCH_REPORT_START_DATE,
    FINANCIAL_REPORT_DATES,
    LABEL_YEARS,
    LOG_DIR,
    PROCESSED_DIR,
    RAW_CNINFO_DIR,
    RAW_FINANCIAL_DIR,
    RESULT_DIR,
    RISK_WARNING_END_DATE,
    RISK_WARNING_START_DATE,
    ensure_directories,
)


FINANCIAL_NAME_PATTERN = re.compile(
    r"银行|证券|保险|信托|期货|金融|金控|财险|人寿|券商|资本|投行|农商行|城商行"
)
ST_NAME_PATTERN = re.compile(r"(^|[\s\*])ST|退")
RISK_EVIDENCE_PATTERN = re.compile(
    r"风险警示|退市风险|其他风险|特别处理|实施ST|实施\*ST|撤销.*风险警示|被实施|股票简称.*ST|终止上市|退市"
)


def safe_call(func, *args, retries=4, sleep_seconds=2, **kwargs):
    errors = []
    for attempt in range(1, retries + 1):
        try:
            return func(*args, **kwargs), ""
        except Exception as exc:
            errors.append(f"attempt {attempt}: {type(exc).__name__}: {exc}")
            if attempt < retries:
                time.sleep(sleep_seconds)
    return None, " | ".join(errors)


def normalize_code(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().split(".")[0].zfill(6)


def normalize_name(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).replace(" ", "").replace("Ａ", "A").strip()


def report_year_from_title(title: str):
    match = re.search(r"(20\d{2})\s*年年度报告", str(title))
    return int(match.group(1)) if match else None


def fetch_stock_universe():
    df, error = safe_call(ak.stock_info_a_code_name)
    if error:
        raise RuntimeError(f"stock_info_a_code_name failed: {error}")

    df = df.rename(columns={"code": "stock_code", "name": "stock_name"}).copy()
    df["stock_code"] = df["stock_code"].map(normalize_code)
    df["stock_name_raw"] = df["stock_name"]
    df["stock_name"] = df["stock_name"].map(normalize_name)
    df["is_current_st_name"] = df["stock_name"].str.upper().str.contains("ST", regex=False).astype(int)
    df["is_financial_name_rule"] = df["stock_name"].str.contains(FINANCIAL_NAME_PATTERN).astype(int)
    df["is_a_share_code_rule"] = df["stock_code"].str.match(r"^(00|30|60|68|83|87|92)\d{4}$").astype(int)
    df["is_model_universe"] = (
        (df["is_a_share_code_rule"] == 1) & (df["is_financial_name_rule"] == 0)
    ).astype(int)
    df = df.drop_duplicates(subset=["stock_code"]).sort_values("stock_code")
    df.to_csv(RAW_CNINFO_DIR / "stock_a_code_name_raw.csv", index=False, encoding="utf-8-sig")
    df.to_csv(PROCESSED_DIR / "stock_universe_clean.csv", index=False, encoding="utf-8-sig")
    return df


def choose_batch_companies(stock_universe: pd.DataFrame, max_companies: int) -> pd.DataFrame:
    model_df = stock_universe[stock_universe["is_model_universe"] == 1].copy()
    st_df = model_df[model_df["is_current_st_name"] == 1].sort_values("stock_code")
    non_st_df = model_df[model_df["is_current_st_name"] == 0].sort_values("stock_code")

    if max_companies <= 0 or max_companies >= len(model_df):
        selected = model_df
    else:
        st_take = min(len(st_df), max(1, max_companies // 3))
        non_st_take = max_companies - st_take
        selected = pd.concat([st_df.head(st_take), non_st_df.head(non_st_take)], ignore_index=True)
        selected = selected.drop_duplicates(subset=["stock_code"]).head(max_companies)

    selected = selected.sort_values("stock_code").reset_index(drop=True)
    selected.to_csv(PROCESSED_DIR / "batch_company_universe.csv", index=False, encoding="utf-8-sig")
    return selected


def fetch_financial_statements():
    errors = []
    frames = []
    datasets = [
        ("balance_sheet", ak.stock_zcfz_em),
        ("income_statement", ak.stock_lrb_em),
        ("cash_flow_statement", ak.stock_xjll_em),
    ]
    for report_date in FINANCIAL_REPORT_DATES:
        for dataset_name, func in datasets:
            df, error = safe_call(func, date=report_date, retries=5, sleep_seconds=3)
            if error:
                errors.append(
                    {
                        "step": "financial_statement",
                        "dataset": dataset_name,
                        "report_date": report_date,
                        "error": error,
                    }
                )
                continue
            if df is None or df.empty:
                errors.append(
                    {
                        "step": "financial_statement",
                        "dataset": dataset_name,
                        "report_date": report_date,
                        "error": "empty_result",
                    }
                )
                continue
            raw_path = RAW_FINANCIAL_DIR / f"{dataset_name}_{report_date}.csv"
            df.to_csv(raw_path, index=False, encoding="utf-8-sig")

            clean = df.copy()
            clean["stock_code"] = clean["股票代码"].map(normalize_code)
            clean["stock_name"] = clean["股票简称"].map(normalize_name)
            clean["report_date"] = report_date
            clean["feature_year"] = int(report_date[:4])
            clean["dataset"] = dataset_name
            frames.append(clean)
            time.sleep(0.2)

    error_df = pd.DataFrame(errors)
    error_df.to_csv(LOG_DIR / "batch_financial_errors.csv", index=False, encoding="utf-8-sig")
    if not frames:
        raise RuntimeError("No financial statements were fetched.")

    all_financial = pd.concat(frames, ignore_index=True)
    all_financial.to_csv(PROCESSED_DIR / "financial_statements_long_clean.csv", index=False, encoding="utf-8-sig")

    key_cols = ["stock_code", "stock_name", "report_date", "feature_year"]
    merged = None
    for dataset_name in ["balance_sheet", "income_statement", "cash_flow_statement"]:
        part = all_financial[all_financial["dataset"] == dataset_name].copy()
        part = part.drop(columns=["dataset"], errors="ignore")
        rename_map = {
            col: f"{dataset_name}__{col}"
            for col in part.columns
            if col not in key_cols and col not in ["股票代码", "股票简称"]
        }
        part = part.rename(columns=rename_map)
        part = part.drop(columns=["股票代码", "股票简称"], errors="ignore")
        merged = part if merged is None else merged.merge(part, on=key_cols, how="outer")

    merged.to_csv(PROCESSED_DIR / "financial_statements_wide_clean.csv", index=False, encoding="utf-8-sig")
    return all_financial, merged, error_df


def fetch_cninfo_for_companies(companies: pd.DataFrame, category: str, output_name: str, start_date: str, end_date: str, sleep_seconds: float):
    records = []
    errors = []
    for idx, row in companies.iterrows():
        stock_code = row["stock_code"]
        stock_name = row["stock_name"]
        df, error = safe_call(
            ak.stock_zh_a_disclosure_report_cninfo,
            symbol=stock_code,
            market="沪深京",
            category=category,
            start_date=start_date,
            end_date=end_date,
            retries=5,
            sleep_seconds=3,
        )
        if error:
            if "None of [Index" not in error:
                errors.append(
                    {
                        "step": output_name,
                        "stock_code": stock_code,
                        "stock_name": stock_name,
                        "category": category,
                        "error": error,
                    }
                )
            continue
        if df is None or df.empty:
            continue

        raw_path = RAW_CNINFO_DIR / f"{output_name}_{stock_code}.csv"
        df.to_csv(raw_path, index=False, encoding="utf-8-sig")
        for _, item in df.iterrows():
            item_dict = item.to_dict()
            title = str(item_dict.get("公告标题", ""))
            records.append(
                {
                    "stock_code": normalize_code(item_dict.get("代码", stock_code)),
                    "stock_name": normalize_name(item_dict.get("简称", stock_name)),
                    "announcement_title": title,
                    "announcement_date": item_dict.get("公告时间", ""),
                    "announcement_url": item_dict.get("公告链接", ""),
                    "category": category,
                    "source": "cninfo_via_akshare",
                }
            )
        if sleep_seconds:
            time.sleep(sleep_seconds)

    record_df = pd.DataFrame(records)
    error_df = pd.DataFrame(errors)
    record_df.to_csv(PROCESSED_DIR / f"{output_name}.csv", index=False, encoding="utf-8-sig")
    error_df.to_csv(LOG_DIR / f"{output_name}_errors.csv", index=False, encoding="utf-8-sig")
    return record_df, error_df


def clean_annual_reports(raw_reports: pd.DataFrame):
    if raw_reports.empty:
        clean = pd.DataFrame(
            columns=[
                "stock_code",
                "stock_name",
                "report_year",
                "announcement_title",
                "announcement_date",
                "announcement_url",
                "source",
            ]
        )
    else:
        clean = raw_reports.copy()
        clean["report_year"] = clean["announcement_title"].map(report_year_from_title)
        title = clean["announcement_title"].astype(str)
        clean = clean[
            title.str.contains("年度报告", na=False)
            & ~title.str.contains("摘要|英文|取消|已取消", na=False)
            & clean["report_year"].notna()
        ].copy()
        clean["report_year"] = clean["report_year"].astype(int)
        clean = clean.sort_values(["stock_code", "report_year", "announcement_date"])
        clean = clean.drop_duplicates(subset=["stock_code", "report_year"], keep="last")

    clean.to_csv(PROCESSED_DIR / "annual_report_links_clean.csv", index=False, encoding="utf-8-sig")
    return clean


def fetch_name_change_records(companies: pd.DataFrame, sleep_seconds: float):
    records = []
    errors = []
    for _, row in companies.iterrows():
        stock_code = row["stock_code"]
        stock_name = row["stock_name"]
        df, error = safe_call(ak.stock_info_change_name, symbol=stock_code, retries=3, sleep_seconds=2)
        if error:
            errors.append(
                {
                    "step": "name_change",
                    "stock_code": stock_code,
                    "stock_name": stock_name,
                    "error": error,
                }
            )
            continue
        if df is None or df.empty:
            continue
        raw_path = RAW_CNINFO_DIR / f"name_change_{stock_code}.csv"
        df.to_csv(raw_path, index=False, encoding="utf-8-sig")
        for _, item in df.iterrows():
            row_text = " ".join(str(value) for value in item.to_dict().values())
            records.append(
                {
                    "stock_code": stock_code,
                    "stock_name": stock_name,
                    "raw_record": row_text,
                    "contains_st": int("ST" in row_text.upper()),
                    "source": "akshare_stock_info_change_name",
                }
            )
        if sleep_seconds:
            time.sleep(sleep_seconds)
    record_df = pd.DataFrame(records)
    error_df = pd.DataFrame(errors)
    record_df.to_csv(PROCESSED_DIR / "name_change_records_batch.csv", index=False, encoding="utf-8-sig")
    error_df.to_csv(LOG_DIR / "name_change_batch_errors.csv", index=False, encoding="utf-8-sig")
    return record_df, error_df


def build_st_labels(companies: pd.DataFrame, risk_announcements: pd.DataFrame, name_changes: pd.DataFrame):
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
            evidence_rows.append(
                {
                    "stock_code": row["stock_code"],
                    "stock_name": row["stock_name"],
                    "label_year": int(year_match.group(1)),
                    "label_source": "cninfo_special_treatment_announcement",
                    "evidence": title,
                    "evidence_date": date_value,
                    "evidence_url": row.get("announcement_url", ""),
                }
            )

    if not name_changes.empty:
        for _, row in name_changes[name_changes["contains_st"] == 1].iterrows():
            evidence_rows.append(
                {
                    "stock_code": row["stock_code"],
                    "stock_name": row["stock_name"],
                    "label_year": "",
                    "label_source": "name_change_contains_st_no_year_parsed",
                    "evidence": row["raw_record"],
                    "evidence_date": "",
                    "evidence_url": "",
                }
            )

    evidence_df = pd.DataFrame(evidence_rows)
    if evidence_df.empty:
        evidence_df = pd.DataFrame(
            columns=["stock_code", "stock_name", "label_year", "label_source", "evidence", "evidence_date", "evidence_url"]
        )
    evidence_df.to_csv(PROCESSED_DIR / "st_label_evidence.csv", index=False, encoding="utf-8-sig")

    label_rows = []
    evidence_year_df = evidence_df[pd.to_numeric(evidence_df["label_year"], errors="coerce").notna()].copy()
    if not evidence_year_df.empty:
        evidence_year_df["label_year"] = evidence_year_df["label_year"].astype(int)

    for _, company in companies.iterrows():
        for label_year in LABEL_YEARS:
            matched = evidence_year_df[
                (evidence_year_df["stock_code"] == company["stock_code"])
                & (evidence_year_df["label_year"] == label_year)
            ]
            label_rows.append(
                {
                    "stock_code": company["stock_code"],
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
    return labels, evidence_df


def build_quality_checks(stock_universe, companies, financial_wide, annual_clean, labels, errors):
    checks = [
        {"check": "stock_universe_rows", "value": len(stock_universe), "status": "pass" if len(stock_universe) > 0 else "fail"},
        {"check": "batch_company_rows", "value": len(companies), "status": "pass" if len(companies) > 0 else "fail"},
        {"check": "financial_wide_rows", "value": len(financial_wide), "status": "pass" if len(financial_wide) > 0 else "fail"},
        {
            "check": "annual_report_companies",
            "value": annual_clean["stock_code"].nunique() if not annual_clean.empty else 0,
            "status": "pass" if (not annual_clean.empty and annual_clean["stock_code"].nunique() > 0) else "fail",
        },
        {
            "check": "label_rows_expected",
            "value": len(labels),
            "status": "pass" if len(labels) == len(companies) * len(LABEL_YEARS) else "fail",
        },
        {
            "check": "financial_duplicate_keys",
            "value": int(financial_wide.duplicated(["stock_code", "report_date"]).sum()) if not financial_wide.empty else 0,
            "status": "pass" if financial_wide.empty or financial_wide.duplicated(["stock_code", "report_date"]).sum() == 0 else "warn",
        },
        {
            "check": "annual_duplicate_keys",
            "value": int(annual_clean.duplicated(["stock_code", "report_year"]).sum()) if not annual_clean.empty else 0,
            "status": "pass" if annual_clean.empty or annual_clean.duplicated(["stock_code", "report_year"]).sum() == 0 else "warn",
        },
        {"check": "total_error_rows", "value": len(errors), "status": "pass" if len(errors) == 0 else "warn"},
    ]
    check_df = pd.DataFrame(checks)
    check_df.to_csv(RESULT_DIR / "data_quality_checks.csv", index=False, encoding="utf-8-sig")
    return check_df


def main():
    parser = argparse.ArgumentParser(description="Batch data collection and cleaning for ST-risk project.")
    parser.add_argument("--max-companies", type=int, default=200, help="0 means all model-universe companies.")
    parser.add_argument("--sleep", type=float, default=0.2, help="Sleep seconds between per-company CNINFO calls.")
    args = parser.parse_args()

    ensure_directories()
    run_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    stock_universe = fetch_stock_universe()
    companies = choose_batch_companies(stock_universe, args.max_companies)
    financial_long, financial_wide, financial_errors = fetch_financial_statements()

    annual_raw, annual_errors = fetch_cninfo_for_companies(
        companies,
        category="年报",
        output_name="annual_report_links_batch_raw",
        start_date=BATCH_REPORT_START_DATE,
        end_date=BATCH_REPORT_END_DATE,
        sleep_seconds=args.sleep,
    )
    annual_clean = clean_annual_reports(annual_raw)

    risk_raw, risk_errors = fetch_cninfo_for_companies(
        companies,
        category="特别处理和退市",
        output_name="risk_warning_announcements_batch",
        start_date=RISK_WARNING_START_DATE,
        end_date=RISK_WARNING_END_DATE,
        sleep_seconds=args.sleep,
    )
    name_changes, name_errors = fetch_name_change_records(companies, sleep_seconds=args.sleep)
    labels, evidence = build_st_labels(companies, risk_raw, name_changes)

    error_frames = [
        financial_errors,
        annual_errors,
        risk_errors,
        name_errors,
    ]
    all_errors = pd.concat([df for df in error_frames if df is not None and not df.empty], ignore_index=True) if any(
        df is not None and not df.empty for df in error_frames
    ) else pd.DataFrame(columns=["step", "stock_code", "stock_name", "error"])
    all_errors.to_csv(LOG_DIR / "batch_data_cleaning_errors.csv", index=False, encoding="utf-8-sig")

    quality = build_quality_checks(stock_universe, companies, financial_wide, annual_clean, labels, all_errors)
    summary = {
        "run_time": run_time,
        "max_companies_parameter": args.max_companies,
        "stock_universe_rows": len(stock_universe),
        "model_universe_rows": int(stock_universe["is_model_universe"].sum()),
        "batch_company_rows": len(companies),
        "financial_long_rows": len(financial_long),
        "financial_wide_rows": len(financial_wide),
        "annual_raw_rows": len(annual_raw),
        "annual_clean_rows": len(annual_clean),
        "annual_clean_companies": annual_clean["stock_code"].nunique() if not annual_clean.empty else 0,
        "risk_announcement_rows": len(risk_raw),
        "name_change_rows": len(name_changes),
        "st_label_rows": len(labels),
        "positive_st_label_rows": int(labels["is_st_next_year"].sum()) if not labels.empty else 0,
        "st_evidence_rows": len(evidence),
        "error_rows": len(all_errors),
        "quality_fail_rows": int((quality["status"] == "fail").sum()),
        "quality_warn_rows": int((quality["status"] == "warn").sum()),
    }
    pd.DataFrame([summary]).to_csv(RESULT_DIR / "batch_data_cleaning_summary.csv", index=False, encoding="utf-8-sig")

    print("Batch data cleaning finished.")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        ensure_directories()
        (LOG_DIR / "batch_data_cleaning_fatal_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
