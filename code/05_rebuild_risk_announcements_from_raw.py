import pandas as pd

from config import PROCESSED_DIR, RAW_CNINFO_DIR, ensure_directories


def normalize_code(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().split(".")[0].zfill(6)


def normalize_name(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).replace(" ", "").replace("Ａ", "A").strip()


def main():
    ensure_directories()
    records = []
    for path in RAW_CNINFO_DIR.glob("risk_warning_*.csv"):
        fallback_code = path.stem.replace("risk_warning_", "")
        df = pd.read_csv(path, dtype=str)
        if df.empty:
            continue
        for _, row in df.iterrows():
            row_dict = row.to_dict()
            records.append(
                {
                    "stock_code": normalize_code(row_dict.get("代码", fallback_code)),
                    "stock_name": normalize_name(row_dict.get("简称", "")),
                    "announcement_title": str(row_dict.get("公告标题", "")),
                    "announcement_date": row_dict.get("公告时间", ""),
                    "announcement_url": row_dict.get("公告链接", ""),
                    "category": "特别处理和退市",
                    "source": "cninfo_via_akshare_raw_cache",
                }
            )
    out = pd.DataFrame(records)
    if not out.empty:
        out = out.drop_duplicates(
            subset=["stock_code", "announcement_title", "announcement_date", "announcement_url"]
        ).sort_values(["stock_code", "announcement_date", "announcement_title"])
    out.to_csv(PROCESSED_DIR / "risk_warning_announcements_batch.csv", index=False, encoding="utf-8-sig")
    print(f"rebuilt risk_warning_announcements_batch.csv rows={len(out)} companies={out['stock_code'].nunique() if not out.empty else 0}")


if __name__ == "__main__":
    main()
