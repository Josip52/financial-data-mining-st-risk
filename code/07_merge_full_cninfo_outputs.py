"""
Merge and validate full CNINFO crawl outputs from:
- main crawler: data/raw/cninfo/full_a_share
- Agent2:      data/raw/cninfo/full_a_share_agent2
- Agent3:      data/raw/cninfo/full_a_share_agent3_2500_end

The raw file name is treated as the authoritative model-universe stock_code.
CNINFO may return historical codes for some BJSE stocks, so the returned code is
kept separately as cninfo_stock_code.
"""
import re
from pathlib import Path

import pandas as pd
from pandas.errors import EmptyDataError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_CNINFO_DIR = DATA_DIR / "raw" / "cninfo"
PROCESSED_DIR = DATA_DIR / "processed"
RESULT_DIR = PROJECT_ROOT / "outputs" / "results"

STATUS_INPUTS = [
    ("main", PROCESSED_DIR / "full_cninfo_crawl_status.csv"),
    ("agent2_1500_2499", PROCESSED_DIR / "full_cninfo_crawl_status_agent2_1500_2499.csv"),
    ("agent3_2500_end", PROCESSED_DIR / "full_cninfo_crawl_status_agent3_2500_end.csv"),
]

RAW_INPUTS = [
    ("main", RAW_CNINFO_DIR / "full_a_share"),
    ("agent2_1500_2499", RAW_CNINFO_DIR / "full_a_share_agent2"),
    ("agent3_2500_end", RAW_CNINFO_DIR / "full_a_share_agent3_2500_end"),
]

STATUS_OUTPUT = PROCESSED_DIR / "full_cninfo_crawl_status_merged.csv"
ANNUAL_OUTPUT = PROCESSED_DIR / "full_annual_report_links_clean_merged.csv"
RISK_OUTPUT = PROCESSED_DIR / "full_risk_warning_announcements_merged.csv"
SUMMARY_OUTPUT = PROCESSED_DIR / "full_cninfo_aggregate_summary_merged.csv"
QUALITY_OUTPUT = RESULT_DIR / "full_cninfo_merged_quality_checks.csv"
CODE_MAP_OUTPUT = PROCESSED_DIR / "full_cninfo_stock_code_mapping.csv"

STATUS_RANK = {"failed": 0, "empty": 1, "done": 2}
SOURCE_RANK = {"main": 0, "agent2_1500_2499": 1, "agent3_2500_end": 2}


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


def load_model_universe():
    path = PROCESSED_DIR / "stock_universe_clean.csv"
    df = pd.read_csv(path, dtype={"stock_code": str})
    df["stock_code"] = df["stock_code"].map(normalize_code)
    df["stock_name"] = df["stock_name"].map(normalize_name)
    if "is_model_universe" in df.columns:
        df = df[df["is_model_universe"].astype(str) == "1"].copy()
    return df.drop_duplicates("stock_code").sort_values("stock_code").reset_index(drop=True)


def merge_status(model_universe):
    frames = []
    for source, path in STATUS_INPUTS:
        df = safe_read_csv(path, dtype={"stock_code": str})
        if df.empty:
            continue
        df["crawl_source"] = source
        df["stock_code"] = df["stock_code"].map(normalize_code)
        df["stock_name"] = df["stock_name"].map(normalize_name)
        df["status_rank"] = df["status"].map(STATUS_RANK).fillna(-1).astype(int)
        df["source_rank"] = df["crawl_source"].map(SOURCE_RANK).fillna(-1).astype(int)
        df["last_run_sort"] = pd.to_datetime(df["last_run_time"], errors="coerce")
        frames.append(df)

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values(
        ["stock_code", "mode", "status_rank", "last_run_sort", "source_rank"],
        ascending=[True, True, False, False, False],
    )
    merged = merged.drop_duplicates(["stock_code", "mode"], keep="first")
    merged = merged.drop(columns=["status_rank", "source_rank,"] if "source_rank," in merged.columns else [])
    merged = merged.drop(columns=["status_rank", "source_rank", "last_run_sort"])

    # Add explicit missing rows if any model-universe stock lacks annual/risk status.
    expected = model_universe[["stock_code", "stock_name"]].copy()
    expected = expected.assign(_key=1).merge(pd.DataFrame({"mode": ["annual", "risk"], "_key": [1, 1]}), on="_key")
    expected = expected.drop(columns="_key")
    merged_keys = merged[["stock_code", "mode"]].copy()
    missing = expected.merge(merged_keys, on=["stock_code", "mode"], how="left", indicator=True)
    missing = missing[missing["_merge"] == "left_only"].drop(columns="_merge")
    if not missing.empty:
        missing = missing.assign(
            status="missing",
            row_count=0,
            error="missing_status_after_merge",
            last_run_time="",
            raw_file="",
            crawl_source="missing",
        )
        merged = pd.concat([merged, missing[merged.columns]], ignore_index=True)

    merged = merged.sort_values(["stock_code", "mode"]).reset_index(drop=True)
    merged.to_csv(STATUS_OUTPUT, index=False, encoding="utf-8-sig")
    return merged


def raw_records_for_file(source, path: Path, mode: str):
    if mode == "annual":
        query_stock_code = normalize_code(path.stem.replace("annual_", ""))
    else:
        query_stock_code = normalize_code(path.stem.replace("risk_warning_", ""))
    df = safe_read_csv(path, dtype=str)
    if df.empty:
        return []

    records = []
    for _, row in df.iterrows():
        row_dict = row.to_dict()
        records.append(
            {
                "stock_code": query_stock_code,
                "stock_name": normalize_name(row_dict.get("简称", "")),
                "cninfo_stock_code": normalize_code(row_dict.get("代码", query_stock_code)),
                "announcement_title": str(row_dict.get("公告标题", "")),
                "announcement_date": row_dict.get("公告时间", ""),
                "announcement_url": row_dict.get("公告链接", ""),
                "category": "年报" if mode == "annual" else "特别处理和退市",
                "source": "cninfo_via_akshare_full_crawl",
                "crawl_source": source,
                "raw_file": str(path),
            }
        )
    return records


def aggregate_raw_mode(mode: str):
    records = []
    pattern = "annual_*.csv" if mode == "annual" else "risk_warning_*.csv"
    for source, raw_dir in RAW_INPUTS:
        if not raw_dir.exists():
            continue
        for path in raw_dir.glob(pattern):
            records.extend(raw_records_for_file(source, path, mode))

    out = pd.DataFrame(records)
    if out.empty:
        return out

    out["stock_code"] = out["stock_code"].map(normalize_code)
    out["cninfo_stock_code"] = out["cninfo_stock_code"].map(normalize_code)
    out["stock_name"] = out["stock_name"].map(normalize_name)
    out["source_rank"] = out["crawl_source"].map(SOURCE_RANK).fillna(-1).astype(int)

    if mode == "annual":
        out["report_year"] = out["announcement_title"].map(report_year_from_title)
        title = out["announcement_title"].astype(str)
        out = out[
            title.str.contains("年度报告", na=False)
            & ~title.str.contains("摘要|英文|取消|已取消", na=False)
            & out["report_year"].notna()
        ].copy()
        out["report_year"] = out["report_year"].astype(int)
        out = out.sort_values(["stock_code", "report_year", "announcement_date", "source_rank"])
        out = out.drop_duplicates(["stock_code", "report_year"], keep="last")
        out = out.drop(columns=["source_rank"])
        out = out.sort_values(["stock_code", "report_year"]).reset_index(drop=True)
    else:
        out = out.sort_values(["stock_code", "announcement_date", "announcement_title", "source_rank"])
        out = out.drop_duplicates(["stock_code", "announcement_title", "announcement_date", "announcement_url"], keep="last")
        out = out.drop(columns=["source_rank"])
        out = out.sort_values(["stock_code", "announcement_date", "announcement_title"]).reset_index(drop=True)

    return out


def build_code_mapping(annual, risk, model_universe):
    frames = []
    for mode, df in [("annual", annual), ("risk", risk)]:
        if df.empty:
            continue
        temp = df[["stock_code", "cninfo_stock_code"]].copy()
        temp["mode"] = mode
        frames.append(temp)
    if not frames:
        mapping = model_universe[["stock_code", "stock_name"]].copy()
        mapping["cninfo_stock_codes"] = ""
        mapping["has_cninfo_code_mismatch"] = 0
        return mapping

    observed = pd.concat(frames, ignore_index=True).drop_duplicates()
    grouped = observed.groupby("stock_code")["cninfo_stock_code"].apply(lambda x: ",".join(sorted(set(x)))).reset_index()
    mapping = model_universe[["stock_code", "stock_name"]].merge(grouped, on="stock_code", how="left")
    mapping = mapping.rename(columns={"cninfo_stock_code": "cninfo_stock_codes"})
    mapping["cninfo_stock_codes"] = mapping["cninfo_stock_codes"].fillna("")
    mapping["has_cninfo_code_mismatch"] = mapping.apply(
        lambda row: int(bool(row["cninfo_stock_codes"]) and row["stock_code"] not in row["cninfo_stock_codes"].split(",")),
        axis=1,
    )
    mapping.to_csv(CODE_MAP_OUTPUT, index=False, encoding="utf-8-sig")
    return mapping


def build_quality_checks(model_universe, status, annual, risk, code_mapping):
    expected_status_rows = len(model_universe) * 2
    status_pairs = status[["stock_code", "mode"]].drop_duplicates()
    duplicate_status_pairs = len(status) - len(status_pairs)
    failed_rows = int((status["status"] == "failed").sum())
    missing_rows = int((status["status"] == "missing").sum())

    annual_duplicates = int(annual.duplicated(["stock_code", "report_year"]).sum()) if not annual.empty else 0
    risk_duplicates = int(
        risk.duplicated(["stock_code", "announcement_title", "announcement_date", "announcement_url"]).sum()
    ) if not risk.empty else 0

    checks = [
        ("model_universe_companies", len(model_universe), 5438, "pass" if len(model_universe) == 5438 else "warn"),
        ("merged_status_rows", len(status), expected_status_rows, "pass" if len(status) == expected_status_rows else "fail"),
        ("merged_status_companies", status["stock_code"].nunique(), len(model_universe), "pass" if status["stock_code"].nunique() == len(model_universe) else "fail"),
        ("duplicate_status_pairs", duplicate_status_pairs, 0, "pass" if duplicate_status_pairs == 0 else "fail"),
        ("failed_status_rows", failed_rows, 0, "pass" if failed_rows == 0 else "fail"),
        ("missing_status_rows", missing_rows, 0, "pass" if missing_rows == 0 else "fail"),
        ("annual_rows", len(annual), "", "info"),
        ("annual_companies", annual["stock_code"].nunique() if not annual.empty else 0, "", "info"),
        ("annual_duplicate_stock_year", annual_duplicates, 0, "pass" if annual_duplicates == 0 else "fail"),
        ("risk_rows", len(risk), "", "info"),
        ("risk_companies", risk["stock_code"].nunique() if not risk.empty else 0, "", "info"),
        ("risk_duplicate_key_rows", risk_duplicates, 0, "pass" if risk_duplicates == 0 else "fail"),
        ("cninfo_code_mismatch_companies", int(code_mapping["has_cninfo_code_mismatch"].sum()), "", "info"),
    ]
    quality = pd.DataFrame(checks, columns=["check_name", "actual", "expected", "status"])
    quality.to_csv(QUALITY_OUTPUT, index=False, encoding="utf-8-sig")
    return quality


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    model_universe = load_model_universe()
    status = merge_status(model_universe)
    annual = aggregate_raw_mode("annual")
    risk = aggregate_raw_mode("risk")

    annual.to_csv(ANNUAL_OUTPUT, index=False, encoding="utf-8-sig")
    risk.to_csv(RISK_OUTPUT, index=False, encoding="utf-8-sig")

    code_mapping = build_code_mapping(annual, risk, model_universe)
    summary = {
        "status_rows": len(status),
        "status_companies": status["stock_code"].nunique(),
        "annual_rows": len(annual),
        "annual_companies": annual["stock_code"].nunique() if not annual.empty else 0,
        "risk_rows": len(risk),
        "risk_companies": risk["stock_code"].nunique() if not risk.empty else 0,
        "cninfo_code_mismatch_companies": int(code_mapping["has_cninfo_code_mismatch"].sum()),
    }
    pd.DataFrame([summary]).to_csv(SUMMARY_OUTPUT, index=False, encoding="utf-8-sig")
    quality = build_quality_checks(model_universe, status, annual, risk, code_mapping)

    print("Merged CNINFO outputs finished.")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print("\nQuality checks:")
    print(quality.to_string(index=False))


if __name__ == "__main__":
    main()
