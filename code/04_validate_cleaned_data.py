import pandas as pd
import importlib.util
from pathlib import Path
from pandas.errors import EmptyDataError

from config import LABEL_YEARS, LOG_DIR, PROCESSED_DIR, RESULT_DIR, ensure_directories


def load_build_labels():
    module_path = Path(__file__).resolve().parent / "03_build_st_labels.py"
    spec = importlib.util.spec_from_file_location("build_st_labels_module", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_labels


def read_csv(path, **kwargs):
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, **kwargs)
    except EmptyDataError:
        return pd.DataFrame()


def main():
    ensure_directories()
    build_labels = load_build_labels()
    stock = read_csv(PROCESSED_DIR / "stock_universe_clean.csv", dtype={"stock_code": str})
    companies = read_csv(PROCESSED_DIR / "batch_company_universe.csv", dtype={"stock_code": str})
    financial = read_csv(PROCESSED_DIR / "financial_statements_wide_clean.csv", dtype={"stock_code": str})
    annual = read_csv(PROCESSED_DIR / "annual_report_links_clean.csv", dtype={"stock_code": str})
    risk = read_csv(PROCESSED_DIR / "risk_warning_announcements_batch.csv", dtype={"stock_code": str})

    labels, evidence = build_labels(companies, risk)

    error_files = [
        LOG_DIR / "batch_financial_errors.csv",
        LOG_DIR / "annual_report_links_batch_raw_errors.csv",
        LOG_DIR / "risk_warning_announcements_batch_errors.csv",
    ]
    error_rows = 0
    for path in error_files:
        df = read_csv(path)
        error_rows += len(df)

    checks = [
        {
            "check": "stock_universe_nonempty",
            "value": len(stock),
            "status": "pass" if len(stock) > 0 else "fail",
        },
        {
            "check": "batch_company_count",
            "value": len(companies),
            "status": "pass" if len(companies) > 0 else "fail",
        },
        {
            "check": "financial_rows_nonempty",
            "value": len(financial),
            "status": "pass" if len(financial) > 0 else "fail",
        },
        {
            "check": "financial_duplicate_stock_year",
            "value": int(financial.duplicated(["stock_code", "report_date"]).sum()) if len(financial) else 0,
            "status": "pass" if len(financial) and financial.duplicated(["stock_code", "report_date"]).sum() == 0 else "fail",
        },
        {
            "check": "annual_companies_covered",
            "value": annual["stock_code"].nunique() if len(annual) else 0,
            "status": "pass" if len(annual) and annual["stock_code"].nunique() == len(companies) else "warn",
        },
        {
            "check": "annual_duplicate_stock_year",
            "value": int(annual.duplicated(["stock_code", "report_year"]).sum()) if len(annual) else 0,
            "status": "pass" if len(annual) and annual.duplicated(["stock_code", "report_year"]).sum() == 0 else "fail",
        },
        {
            "check": "st_label_expected_rows",
            "value": len(labels),
            "status": "pass" if len(labels) == len(companies) * len(LABEL_YEARS) else "fail",
        },
        {
            "check": "st_evidence_nonempty",
            "value": len(evidence),
            "status": "pass" if len(evidence) > 0 else "warn",
        },
        {
            "check": "error_log_rows",
            "value": error_rows,
            "status": "pass" if error_rows == 0 else "warn",
        },
    ]
    check_df = pd.DataFrame(checks)
    check_df.to_csv(RESULT_DIR / "data_quality_checks.csv", index=False, encoding="utf-8-sig")

    summary = {
        "stock_universe_rows": len(stock),
        "model_universe_rows": int(stock["is_model_universe"].sum()) if "is_model_universe" in stock.columns and len(stock) else 0,
        "batch_company_rows": len(companies),
        "financial_wide_rows": len(financial),
        "annual_clean_rows": len(annual),
        "annual_clean_companies": annual["stock_code"].nunique() if len(annual) else 0,
        "risk_announcement_rows": len(risk),
        "risk_announcement_companies": risk["stock_code"].nunique() if len(risk) else 0,
        "st_label_rows": len(labels),
        "positive_st_label_rows": int(labels["is_st_next_year"].sum()) if len(labels) else 0,
        "st_evidence_rows": len(evidence),
        "quality_fail_rows": int((check_df["status"] == "fail").sum()),
        "quality_warn_rows": int((check_df["status"] == "warn").sum()),
        "error_log_rows": error_rows,
    }
    pd.DataFrame([summary]).to_csv(RESULT_DIR / "batch_data_cleaning_summary.csv", index=False, encoding="utf-8-sig")
    print("Cleaned data validation finished.")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
