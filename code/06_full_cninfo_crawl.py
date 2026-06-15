import argparse
import re
import time
import traceback
from datetime import datetime
from pathlib import Path

import akshare as ak
import pandas as pd
from pandas.errors import EmptyDataError

from config import (
    BATCH_REPORT_END_DATE,
    BATCH_REPORT_START_DATE,
    LOG_DIR,
    PROCESSED_DIR,
    RAW_CNINFO_DIR,
    RISK_WARNING_END_DATE,
    RISK_WARNING_START_DATE,
    ensure_directories,
)


FULL_RAW_DIR = RAW_CNINFO_DIR / "full_a_share"
STATUS_PATH = PROCESSED_DIR / "full_cninfo_crawl_status.csv"
ANNUAL_OUTPUT = PROCESSED_DIR / "full_annual_report_links_clean.csv"
RISK_OUTPUT = PROCESSED_DIR / "full_risk_warning_announcements.csv"
ERROR_PATH = LOG_DIR / "full_cninfo_crawl_errors.csv"


MODE_CONFIG = {
    "annual": {
        "category": "年报",
        "start_date": BATCH_REPORT_START_DATE,
        "end_date": BATCH_REPORT_END_DATE,
        "prefix": "annual",
    },
    "risk": {
        "category": "特别处理和退市",
        "start_date": RISK_WARNING_START_DATE,
        "end_date": RISK_WARNING_END_DATE,
        "prefix": "risk_warning",
    },
}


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


def safe_read_csv(path: Path, **kwargs):
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, **kwargs)
    except EmptyDataError:
        return pd.DataFrame()


def safe_call(func, *args, retries=4, sleep_seconds=2, **kwargs):
    errors = []
    for attempt in range(1, retries + 1):
        try:
            return func(*args, **kwargs), ""
        except Exception as exc:
            message = f"attempt {attempt}: {type(exc).__name__}: {exc}"
            errors.append(message)
            if attempt < retries:
                time.sleep(sleep_seconds)
    return None, " | ".join(errors)


def is_empty_cninfo_error(error: str) -> bool:
    return "None of [Index" in error or "are in the [columns]" in error


def load_universe(max_companies: int):
    path = PROCESSED_DIR / "stock_universe_clean.csv"
    if not path.exists():
        raise FileNotFoundError("Missing stock_universe_clean.csv; run code/02_batch_data_cleaning.py first.")
    df = pd.read_csv(path, dtype={"stock_code": str})
    df["stock_code"] = df["stock_code"].map(normalize_code)
    df["stock_name"] = df["stock_name"].map(normalize_name)
    if "is_model_universe" in df.columns:
        df = df[df["is_model_universe"] == 1].copy()
    df = df.drop_duplicates("stock_code").sort_values("stock_code")
    if max_companies > 0:
        df = df.head(max_companies)
    return df.reset_index(drop=True)


def load_status():
    status = safe_read_csv(STATUS_PATH, dtype={"stock_code": str})
    if status.empty:
        return pd.DataFrame(
            columns=["stock_code", "stock_name", "mode", "status", "row_count", "error", "last_run_time", "raw_file"]
        )
    status["stock_code"] = status["stock_code"].map(normalize_code)
    return status


def save_status(status):
    status.to_csv(STATUS_PATH, index=False, encoding="utf-8-sig")


def status_lookup(status):
    lookup = {}
    for _, row in status.iterrows():
        lookup[(row["stock_code"], row["mode"])] = row.to_dict()
    return lookup


def upsert_status(status, row):
    key_mask = (status["stock_code"] == row["stock_code"]) & (status["mode"] == row["mode"])
    if key_mask.any():
        for col, value in row.items():
            status.loc[key_mask, col] = value
    else:
        status = pd.concat([status, pd.DataFrame([row])], ignore_index=True)
    return status


def raw_path_for(mode, stock_code):
    prefix = MODE_CONFIG[mode]["prefix"]
    return FULL_RAW_DIR / f"{prefix}_{stock_code}.csv"


def crawl_one(stock_code, stock_name, mode, retries, retry_sleep):
    config = MODE_CONFIG[mode]
    df, error = safe_call(
        ak.stock_zh_a_disclosure_report_cninfo,
        symbol=stock_code,
        market="沪深京",
        category=config["category"],
        start_date=config["start_date"],
        end_date=config["end_date"],
        retries=retries,
        sleep_seconds=retry_sleep,
    )
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    path = raw_path_for(mode, stock_code)

    if error:
        if is_empty_cninfo_error(error):
            pd.DataFrame().to_csv(path, index=False, encoding="utf-8-sig")
            return {
                "stock_code": stock_code,
                "stock_name": stock_name,
                "mode": mode,
                "status": "empty",
                "row_count": 0,
                "error": "",
                "last_run_time": now,
                "raw_file": str(path),
            }, None
        return {
            "stock_code": stock_code,
            "stock_name": stock_name,
            "mode": mode,
            "status": "failed",
            "row_count": 0,
            "error": error,
            "last_run_time": now,
            "raw_file": str(path),
        }, {
            "stock_code": stock_code,
            "stock_name": stock_name,
            "mode": mode,
            "error": error,
            "time": now,
        }

    if df is None or df.empty:
        pd.DataFrame().to_csv(path, index=False, encoding="utf-8-sig")
        return {
            "stock_code": stock_code,
            "stock_name": stock_name,
            "mode": mode,
            "status": "empty",
            "row_count": 0,
            "error": "",
            "last_run_time": now,
            "raw_file": str(path),
        }, None

    df.to_csv(path, index=False, encoding="utf-8-sig")
    return {
        "stock_code": stock_code,
        "stock_name": stock_name,
        "mode": mode,
        "status": "done",
        "row_count": len(df),
        "error": "",
        "last_run_time": now,
        "raw_file": str(path),
    }, None


def aggregate_mode(mode):
    records = []
    prefix = MODE_CONFIG[mode]["prefix"]
    for path in FULL_RAW_DIR.glob(f"{prefix}_*.csv"):
        stock_code = path.stem.replace(f"{prefix}_", "")
        df = safe_read_csv(path, dtype=str)
        if df.empty:
            continue
        for _, row in df.iterrows():
            row_dict = row.to_dict()
            records.append(
                {
                    "stock_code": normalize_code(row_dict.get("代码", stock_code)),
                    "stock_name": normalize_name(row_dict.get("简称", "")),
                    "announcement_title": str(row_dict.get("公告标题", "")),
                    "announcement_date": row_dict.get("公告时间", ""),
                    "announcement_url": row_dict.get("公告链接", ""),
                    "category": MODE_CONFIG[mode]["category"],
                    "source": "cninfo_via_akshare_full_crawl",
                }
            )

    out = pd.DataFrame(records)
    if mode == "annual":
        if not out.empty:
            out["report_year"] = out["announcement_title"].map(report_year_from_title)
            title = out["announcement_title"].astype(str)
            out = out[
                title.str.contains("年度报告", na=False)
                & ~title.str.contains("摘要|英文|取消|已取消", na=False)
                & out["report_year"].notna()
            ].copy()
            out["report_year"] = out["report_year"].astype(int)
            out = out.sort_values(["stock_code", "report_year", "announcement_date"])
            out = out.drop_duplicates(["stock_code", "report_year"], keep="last")
        out.to_csv(ANNUAL_OUTPUT, index=False, encoding="utf-8-sig")
    else:
        if not out.empty:
            out = out.drop_duplicates(["stock_code", "announcement_title", "announcement_date", "announcement_url"])
            out = out.sort_values(["stock_code", "announcement_date", "announcement_title"])
        out.to_csv(RISK_OUTPUT, index=False, encoding="utf-8-sig")
    return out


def aggregate_all():
    annual = aggregate_mode("annual")
    risk = aggregate_mode("risk")
    summary = {
        "annual_rows": len(annual),
        "annual_companies": annual["stock_code"].nunique() if not annual.empty else 0,
        "risk_rows": len(risk),
        "risk_companies": risk["stock_code"].nunique() if not risk.empty else 0,
    }
    pd.DataFrame([summary]).to_csv(PROCESSED_DIR / "full_cninfo_aggregate_summary.csv", index=False, encoding="utf-8-sig")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Resumable full A-share CNINFO crawler.")
    parser.add_argument("--mode", choices=["annual", "risk", "both"], default="both")
    parser.add_argument("--chunk-size", type=int, default=300)
    parser.add_argument("--sleep", type=float, default=0.2)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--retry-sleep", type=float, default=2)
    parser.add_argument("--max-companies", type=int, default=0)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    ensure_directories()
    FULL_RAW_DIR.mkdir(parents=True, exist_ok=True)

    if args.aggregate_only:
        summary = aggregate_all()
        print("Aggregation finished.")
        for key, value in summary.items():
            print(f"{key}: {value}")
        return

    universe = load_universe(args.max_companies)
    status = load_status()
    lookup = status_lookup(status)
    modes = ["annual", "risk"] if args.mode == "both" else [args.mode]
    errors = []
    processed = 0

    for _, stock in universe.iterrows():
        stock_code = stock["stock_code"]
        stock_name = stock["stock_name"]
        for mode in modes:
            existing = lookup.get((stock_code, mode))
            if existing and existing.get("status") in {"done", "empty"}:
                continue
            if existing and existing.get("status") == "failed" and not args.retry_failed:
                continue
            if processed >= args.chunk_size:
                break

            row, error_row = crawl_one(stock_code, stock_name, mode, args.retries, args.retry_sleep)
            status = upsert_status(status, row)
            lookup[(stock_code, mode)] = row
            if error_row:
                errors.append(error_row)
            processed += 1
            if processed % 25 == 0:
                save_status(status)
            time.sleep(args.sleep)
        if processed >= args.chunk_size:
            break

    save_status(status)
    error_df = pd.DataFrame(errors)
    if ERROR_PATH.exists():
        old_errors = safe_read_csv(ERROR_PATH, dtype={"stock_code": str})
        if not old_errors.empty or not error_df.empty:
            error_df = pd.concat([old_errors, error_df], ignore_index=True)
    error_df.to_csv(ERROR_PATH, index=False, encoding="utf-8-sig")
    summary = aggregate_all()

    status_counts = status.groupby(["mode", "status"]).size().reset_index(name="count") if not status.empty else pd.DataFrame()
    status_counts.to_csv(PROCESSED_DIR / "full_cninfo_crawl_status_counts.csv", index=False, encoding="utf-8-sig")

    print("Full CNINFO crawl chunk finished.")
    print(f"processed_this_run: {processed}")
    print(f"universe_companies: {len(universe)}")
    for key, value in summary.items():
        print(f"{key}: {value}")
    if not status_counts.empty:
        print(status_counts.to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        ensure_directories()
        (LOG_DIR / "full_cninfo_crawl_fatal_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
