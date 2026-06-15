import traceback
import time
from datetime import datetime

import akshare as ak
import pandas as pd

from config import (
    FINANCIAL_REPORT_DATES,
    INTERIM_DIR,
    LOG_DIR,
    PROCESSED_DIR,
    REPORT_CATEGORY,
    REPORT_END_DATE,
    REPORT_START_DATE,
    RESULT_DIR,
    SAMPLE_STOCKS,
    ensure_directories,
)


def safe_call(func, *args, retries=3, sleep_seconds=2, **kwargs):
    errors = []
    for attempt in range(1, retries + 1):
        try:
            data = func(*args, **kwargs)
            return data, ""
        except Exception as exc:
            errors.append(f"attempt {attempt}: {type(exc).__name__}: {exc}")
            if attempt < retries:
                time.sleep(sleep_seconds)
    return None, " | ".join(errors)


def collect_annual_report_links(stock):
    df, error = safe_call(
        ak.stock_zh_a_disclosure_report_cninfo,
        symbol=stock["stock_code"],
        market=stock["market"],
        category=REPORT_CATEGORY,
        start_date=REPORT_START_DATE,
        end_date=REPORT_END_DATE,
        retries=5,
        sleep_seconds=3,
    )
    if error:
        return [], error
    if df is None or df.empty:
        return [], ""

    records = []
    for _, row in df.iterrows():
        row_dict = row.to_dict()
        title = str(row_dict.get("公告标题", row_dict.get("title", "")))
        if "年度报告" not in title:
            continue
        if any(word in title for word in ["摘要", "英文", "取消"]):
            continue
        records.append(
            {
                "stock_code": stock["stock_code"],
                "stock_name": stock["stock_name"],
                "announcement_title": title,
                "announcement_date": row_dict.get("公告时间", row_dict.get("date", "")),
                "announcement_url": row_dict.get("公告链接", row_dict.get("url", "")),
                "source": "cninfo_via_akshare",
            }
        )
    return records, ""


def collect_name_change(stock):
    df, error = safe_call(ak.stock_info_change_name, symbol=stock["stock_code"])
    if error:
        return [], error
    if df is None or df.empty:
        return [], ""

    records = []
    for _, row in df.iterrows():
        row_dict = row.to_dict()
        old_name = str(row_dict.get("变更前", row_dict.get("证券简称", row_dict.get("name", ""))))
        new_name = str(row_dict.get("变更后", row_dict.get("证券简称", row_dict.get("name", ""))))
        all_text = " ".join(str(value) for value in row_dict.values())
        records.append(
            {
                "stock_code": stock["stock_code"],
                "stock_name": stock["stock_name"],
                "raw_record": all_text,
                "contains_st": int("ST" in all_text.upper()),
                "source": "akshare_stock_info_change_name",
            }
        )
    return records, ""


def build_financial_availability(sample_codes):
    availability = []
    financial_errors = []
    for report_date in FINANCIAL_REPORT_DATES:
        for dataset_name, func in [
            ("balance_sheet", ak.stock_zcfz_em),
            ("income_statement", ak.stock_lrb_em),
            ("cash_flow_statement", ak.stock_xjll_em),
        ]:
            df, error = safe_call(func, date=report_date)
            if error:
                financial_errors.append(
                    {
                        "report_date": report_date,
                        "dataset": dataset_name,
                        "status": "failed",
                        "error": error,
                    }
                )
                continue
            if df is None or df.empty:
                financial_errors.append(
                    {
                        "report_date": report_date,
                        "dataset": dataset_name,
                        "status": "empty",
                        "error": "empty_result",
                    }
                )
                continue

            columns = list(df.columns)
            code_col = next((col for col in columns if "代码" in str(col)), None)
            if code_col is None:
                financial_errors.append(
                    {
                        "report_date": report_date,
                        "dataset": dataset_name,
                        "status": "failed",
                        "error": f"stock code column not found; columns={columns}",
                    }
                )
                continue

            df[code_col] = df[code_col].astype(str).str.zfill(6)
            matched = df[df[code_col].isin(sample_codes)].copy()
            interim_path = INTERIM_DIR / f"{dataset_name}_{report_date}_sample.csv"
            matched.to_csv(interim_path, index=False, encoding="utf-8-sig")
            for code in sample_codes:
                availability.append(
                    {
                        "stock_code": code,
                        "report_date": report_date,
                        "dataset": dataset_name,
                        "available": int(code in set(matched[code_col])),
                        "source": "eastmoney_via_akshare",
                        "saved_file": str(interim_path.relative_to(INTERIM_DIR.parent)),
                    }
                )
    return availability, financial_errors


def main():
    ensure_directories()
    run_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sample_df = pd.DataFrame(SAMPLE_STOCKS)
    sample_df.to_csv(PROCESSED_DIR / "sample_20_companies.csv", index=False, encoding="utf-8-sig")

    annual_reports = []
    name_changes = []
    probe_errors = []

    for stock in SAMPLE_STOCKS:
        report_records, report_error = collect_annual_report_links(stock)
        annual_reports.extend(report_records)
        if report_error:
            probe_errors.append(
                {
                    "stock_code": stock["stock_code"],
                    "stock_name": stock["stock_name"],
                    "step": "annual_report_links",
                    "status": "failed_or_empty",
                    "error": report_error,
                }
            )

        name_records, name_error = collect_name_change(stock)
        name_changes.extend(name_records)
        if name_error:
            probe_errors.append(
                {
                    "stock_code": stock["stock_code"],
                    "stock_name": stock["stock_name"],
                    "step": "name_change",
                    "status": "failed_or_empty",
                    "error": name_error,
                }
            )
        time.sleep(1)

    report_df = pd.DataFrame(annual_reports)
    name_change_df = pd.DataFrame(name_changes)
    report_df.to_csv(PROCESSED_DIR / "sample_20_annual_report_links.csv", index=False, encoding="utf-8-sig")
    name_change_df.to_csv(PROCESSED_DIR / "sample_20_name_change_records.csv", index=False, encoding="utf-8-sig")

    sample_codes = [item["stock_code"] for item in SAMPLE_STOCKS]
    availability, financial_errors = build_financial_availability(sample_codes)
    availability_df = pd.DataFrame(availability)
    financial_error_df = pd.DataFrame(financial_errors)
    availability_df.to_csv(PROCESSED_DIR / "sample_20_financial_availability.csv", index=False, encoding="utf-8-sig")
    financial_error_df.to_csv(LOG_DIR / "financial_source_errors.csv", index=False, encoding="utf-8-sig")

    if probe_errors:
        pd.DataFrame(probe_errors).to_csv(LOG_DIR / "sample_20_probe_errors.csv", index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame(columns=["stock_code", "stock_name", "step", "status", "error"]).to_csv(
            LOG_DIR / "sample_20_probe_errors.csv", index=False, encoding="utf-8-sig"
        )

    summary = {
        "run_time": run_time,
        "sample_company_count": len(SAMPLE_STOCKS),
        "annual_report_link_count": len(report_df),
        "companies_with_annual_report_links": report_df["stock_code"].nunique() if not report_df.empty else 0,
        "name_change_record_count": len(name_change_df),
        "companies_with_name_change_records": name_change_df["stock_code"].nunique() if not name_change_df.empty else 0,
        "financial_availability_rows": len(availability_df),
        "financial_available_cells": int(availability_df["available"].sum()) if not availability_df.empty else 0,
        "probe_error_count": len(probe_errors),
        "financial_error_count": len(financial_errors),
    }
    pd.DataFrame([summary]).to_csv(RESULT_DIR / "sample_20_probe_summary.csv", index=False, encoding="utf-8-sig")

    print("20-company data probe finished.")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        ensure_directories()
        error_path = LOG_DIR / "fatal_error.txt"
        error_path.write_text(traceback.format_exc(), encoding="utf-8")
        raise
