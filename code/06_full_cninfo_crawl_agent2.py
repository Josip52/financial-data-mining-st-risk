"""
Agent2: Full CNINFO crawl for stocks iloc[1500:2500].
Independent of agent1. Uses separate output directories and status file.
Resumable - skips done/empty stocks, saves checkpoint every 25 queries.
"""
import re
import time
import traceback
from datetime import datetime
from pathlib import Path

import akshare as ak
import pandas as pd
from pandas.errors import EmptyDataError

# Paths from config.py pattern
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
LOG_DIR = OUTPUT_DIR / "logs"
RAW_CNINFO_DIR = RAW_DIR / "cninfo"

BATCH_REPORT_START_DATE = "20180101"
BATCH_REPORT_END_DATE = "20250430"
RISK_WARNING_START_DATE = "20190101"
RISK_WARNING_END_DATE = "20241231"

# ============================================================
# AGENT2 specific paths
# ============================================================
FULL_RAW_DIR = RAW_CNINFO_DIR / "full_a_share_agent2"
STATUS_PATH = PROCESSED_DIR / "full_cninfo_crawl_status_agent2_1500_2499.csv"
ANNUAL_OUTPUT = PROCESSED_DIR / "full_annual_report_links_clean_agent2_1500_2499.csv"
RISK_OUTPUT = PROCESSED_DIR / "full_risk_warning_announcements_agent2_1500_2499.csv"
SUMMARY_PATH = PROCESSED_DIR / "full_cninfo_aggregate_summary_agent2_1500_2499.csv"
ERROR_PATH = LOG_DIR / "full_cninfo_crawl_errors_agent2_1500_2499.csv"

SLICE_START = 1500
SLICE_END = 2500  # iloc[1500:2500]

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


def load_universe():
    path = PROCESSED_DIR / "stock_universe_clean.csv"
    if not path.exists():
        raise FileNotFoundError("Missing stock_universe_clean.csv")
    df = pd.read_csv(path, dtype={"stock_code": str})
    df["stock_code"] = df["stock_code"].map(normalize_code)
    df["stock_name"] = df["stock_name"].map(normalize_name)
    if "is_model_universe" in df.columns:
        df = df[df["is_model_universe"] == 1].copy()
    df = df.drop_duplicates("stock_code").sort_values("stock_code").reset_index(drop=True)
    # Agent2 slice
    df = df.iloc[SLICE_START:SLICE_END].reset_index(drop=True)
    return df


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


def crawl_one(stock_code, stock_name, mode):
    config = MODE_CONFIG[mode]
    df, error = safe_call(
        ak.stock_zh_a_disclosure_report_cninfo,
        symbol=stock_code,
        market="沪深京",
        category=config["category"],
        start_date=config["start_date"],
        end_date=config["end_date"],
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
    pd.DataFrame([summary]).to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")
    return summary


def main():
    FULL_RAW_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    universe = load_universe()
    print(f"Agent2: slice iloc[{SLICE_START}:{SLICE_END}], {len(universe)} stocks")
    print(f"  First: {universe.iloc[0]['stock_code']} {universe.iloc[0]['stock_name']}")
    print(f"  Last:  {universe.iloc[-1]['stock_code']} {universe.iloc[-1]['stock_name']}")

    status = load_status()
    lookup = status_lookup(status)
    modes = ["annual", "risk"]
    errors = []
    processed = 0
    skipped = 0

    for _, stock in universe.iterrows():
        stock_code = stock["stock_code"]
        stock_name = stock["stock_name"]
        for mode in modes:
            existing = lookup.get((stock_code, mode))
            if existing and existing.get("status") in {"done", "empty"}:
                skipped += 1
                continue
            if existing and existing.get("status") == "failed":
                continue

            row, error_row = crawl_one(stock_code, stock_name, mode)
            status = upsert_status(status, row)
            lookup[(stock_code, mode)] = row
            if error_row:
                errors.append(error_row)
            processed += 1

            if processed % 10 == 0:
                done_c = len(status[status["status"] == "done"])
                empty_c = len(status[status["status"] == "empty"])
                failed_c = len(status[status["status"] == "failed"])
                print(f"  [{processed} new] {stock_code} {mode} -> {row['status']} | "
                      f"done={done_c} empty={empty_c} failed={failed_c}")

            if processed % 25 == 0:
                save_status(status)
                print(f"  [checkpoint saved at {processed} new queries]")

            time.sleep(0.2)

    save_status(status)
    print(f"\nFinal checkpoint. Processed {processed} new queries, skipped {skipped} already done.")

    error_df = pd.DataFrame(errors)
    if not error_df.empty:
        error_df.to_csv(ERROR_PATH, index=False, encoding="utf-8-sig")
        print(f"Errors saved: {len(error_df)} rows -> {ERROR_PATH}")

    summary = aggregate_all()
    print("\n========== Agent2 Final Summary ==========")
    print(f"  Slice: iloc[{SLICE_START}:{SLICE_END}]")
    for key, value in summary.items():
        print(f"  {key}: {value}")

    if not status.empty:
        sc = status.groupby(["mode", "status"]).size().reset_index(name="count")
        print("\n  Status breakdown:")
        print(sc.to_string(index=False))

    failed = status[status["status"] == "failed"]
    if not failed.empty:
        print(f"\n  FAILED ({len(failed)} entries):")
        for _, f in failed.iterrows():
            print(f"    {f['stock_code']} {f['stock_name']} {f['mode']}: {str(f['error'])[:120]}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        FULL_RAW_DIR.mkdir(parents=True, exist_ok=True)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        (LOG_DIR / "full_cninfo_crawl_fatal_error_agent2_1500_2499.txt").write_text(
            traceback.format_exc(), encoding="utf-8"
        )
        raise
