"""
Agent3: resumable CNINFO crawl for the remaining model universe.

Default slice: iloc[2500:] from data/processed/stock_universe_clean.csv after:
- filtering is_model_universe == 1
- de-duplicating stock_code
- sorting by stock_code

Outputs are isolated from the main crawler and Agent2.
"""
import argparse
import re
import time
import traceback
from datetime import datetime
from pathlib import Path

import akshare as ak
import pandas as pd
from pandas.errors import EmptyDataError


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

DEFAULT_SLICE_START = 2500
DEFAULT_SLICE_END = 0
DEFAULT_TAG = "agent3_2500_end"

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


def build_paths(tag: str):
    raw_dir = RAW_CNINFO_DIR / f"full_a_share_{tag}"
    return {
        "raw_dir": raw_dir,
        "status": PROCESSED_DIR / f"full_cninfo_crawl_status_{tag}.csv",
        "annual": PROCESSED_DIR / f"full_annual_report_links_clean_{tag}.csv",
        "risk": PROCESSED_DIR / f"full_risk_warning_announcements_{tag}.csv",
        "summary": PROCESSED_DIR / f"full_cninfo_aggregate_summary_{tag}.csv",
        "errors": LOG_DIR / f"full_cninfo_crawl_errors_{tag}.csv",
        "fatal": LOG_DIR / f"full_cninfo_crawl_fatal_error_{tag}.txt",
    }


def load_universe(slice_start: int, slice_end: int):
    path = PROCESSED_DIR / "stock_universe_clean.csv"
    if not path.exists():
        raise FileNotFoundError("Missing stock_universe_clean.csv; run code/02_batch_data_cleaning.py first.")

    df = pd.read_csv(path, dtype={"stock_code": str})
    df["stock_code"] = df["stock_code"].map(normalize_code)
    df["stock_name"] = df["stock_name"].map(normalize_name)
    if "is_model_universe" in df.columns:
        df = df[df["is_model_universe"].astype(str) == "1"].copy()
    df = df.drop_duplicates("stock_code").sort_values("stock_code").reset_index(drop=True)

    if slice_end and slice_end > 0:
        return df.iloc[slice_start:slice_end].reset_index(drop=True), len(df)
    return df.iloc[slice_start:].reset_index(drop=True), len(df)


def load_status(status_path: Path):
    status = safe_read_csv(status_path, dtype={"stock_code": str})
    if status.empty:
        return pd.DataFrame(
            columns=["stock_code", "stock_name", "mode", "status", "row_count", "error", "last_run_time", "raw_file"]
        )
    status["stock_code"] = status["stock_code"].map(normalize_code)
    return status


def save_status(status, status_path: Path):
    status.to_csv(status_path, index=False, encoding="utf-8-sig")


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


def raw_path_for(paths, mode, stock_code):
    prefix = MODE_CONFIG[mode]["prefix"]
    return paths["raw_dir"] / f"{prefix}_{stock_code}.csv"


def crawl_one(paths, stock_code, stock_name, mode, retries, retry_sleep):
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
    path = raw_path_for(paths, mode, stock_code)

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


def aggregate_mode(paths, mode):
    records = []
    prefix = MODE_CONFIG[mode]["prefix"]
    for path in paths["raw_dir"].glob(f"{prefix}_*.csv"):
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
        out.to_csv(paths["annual"], index=False, encoding="utf-8-sig")
    else:
        if not out.empty:
            out = out.drop_duplicates(["stock_code", "announcement_title", "announcement_date", "announcement_url"])
            out = out.sort_values(["stock_code", "announcement_date", "announcement_title"])
        out.to_csv(paths["risk"], index=False, encoding="utf-8-sig")
    return out


def aggregate_all(paths):
    annual = aggregate_mode(paths, "annual")
    risk = aggregate_mode(paths, "risk")
    summary = {
        "annual_rows": len(annual),
        "annual_companies": annual["stock_code"].nunique() if not annual.empty else 0,
        "risk_rows": len(risk),
        "risk_companies": risk["stock_code"].nunique() if not risk.empty else 0,
    }
    pd.DataFrame([summary]).to_csv(paths["summary"], index=False, encoding="utf-8-sig")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Resumable CNINFO crawler for iloc[2500:] by default.")
    parser.add_argument("--slice-start", type=int, default=DEFAULT_SLICE_START)
    parser.add_argument("--slice-end", type=int, default=DEFAULT_SLICE_END, help="0 means run to the end.")
    parser.add_argument("--tag", default=DEFAULT_TAG, help="Suffix for isolated raw/status/output files.")
    parser.add_argument("--mode", choices=["annual", "risk", "both"], default="both")
    parser.add_argument("--sleep", type=float, default=0.2)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--retry-sleep", type=float, default=2)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    paths = build_paths(args.tag)
    paths["raw_dir"].mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if args.aggregate_only:
        summary = aggregate_all(paths)
        print("Aggregation finished.")
        for key, value in summary.items():
            print(f"{key}: {value}")
        return

    universe, total_universe = load_universe(args.slice_start, args.slice_end)
    if universe.empty:
        raise ValueError("Selected universe slice is empty.")

    slice_label = f"iloc[{args.slice_start}:{args.slice_end if args.slice_end else ''}]"
    print(f"Agent3: slice {slice_label}, {len(universe)} stocks from model universe {total_universe}")
    print(f"  First: {universe.iloc[0]['stock_code']} {universe.iloc[0]['stock_name']}")
    print(f"  Last:  {universe.iloc[-1]['stock_code']} {universe.iloc[-1]['stock_name']}")
    print(f"  Raw dir: {paths['raw_dir']}")
    print(f"  Status:  {paths['status']}")

    status = load_status(paths["status"])
    lookup = status_lookup(status)
    modes = ["annual", "risk"] if args.mode == "both" else [args.mode]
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
            if existing and existing.get("status") == "failed" and not args.retry_failed:
                skipped += 1
                continue

            row, error_row = crawl_one(paths, stock_code, stock_name, mode, args.retries, args.retry_sleep)
            status = upsert_status(status, row)
            lookup[(stock_code, mode)] = row
            if error_row:
                errors.append(error_row)
            processed += 1

            if args.print_every > 0 and processed % args.print_every == 0:
                done_c = len(status[status["status"] == "done"])
                empty_c = len(status[status["status"] == "empty"])
                failed_c = len(status[status["status"] == "failed"])
                print(
                    f"  [{processed} new] {stock_code} {mode} -> {row['status']} | "
                    f"done={done_c} empty={empty_c} failed={failed_c}"
                )

            if args.checkpoint_every > 0 and processed % args.checkpoint_every == 0:
                save_status(status, paths["status"])
                print(f"  [checkpoint saved at {processed} new queries]")

            time.sleep(args.sleep)

    save_status(status, paths["status"])
    print(f"\nFinal checkpoint. Processed {processed} new queries, skipped {skipped} existing entries.")

    error_df = pd.DataFrame(errors)
    if paths["errors"].exists():
        old_errors = safe_read_csv(paths["errors"], dtype={"stock_code": str})
        if not old_errors.empty or not error_df.empty:
            error_df = pd.concat([old_errors, error_df], ignore_index=True)
    error_df.to_csv(paths["errors"], index=False, encoding="utf-8-sig")

    summary = aggregate_all(paths)
    print("\n========== Agent3 Summary ==========")
    print(f"  Slice: {slice_label}")
    for key, value in summary.items():
        print(f"  {key}: {value}")

    if not status.empty:
        sc = status.groupby(["mode", "status"]).size().reset_index(name="count")
        print("\n  Status breakdown:")
        print(sc.to_string(index=False))

    failed = status[status["status"] == "failed"]
    if not failed.empty:
        print(f"\n  FAILED ({len(failed)} entries):")
        for _, row in failed.iterrows():
            print(f"    {row['stock_code']} {row['stock_name']} {row['mode']}: {str(row['error'])[:120]}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        paths = build_paths(DEFAULT_TAG)
        paths["raw_dir"].mkdir(parents=True, exist_ok=True)
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        paths["fatal"].write_text(traceback.format_exc(), encoding="utf-8")
        raise
