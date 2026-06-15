"""
Fast rebuild of extract status using pandas merge instead of row-by-row iteration.
"""
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

def parse_ann_id(url: str) -> str:
    m = re.search(r"announcementId=(\d+)", str(url))
    return m.group(1) if m else ""

def main():
    BASE = Path(r"C:\Users\jiang\Desktop\金融数据挖掘 期末作业")
    DL_CSV = BASE / "data/processed/annual_report_pdf_download_status.csv"
    EXT_CSV = BASE / "data/processed/annual_report_text_extract_status.csv"

    # Step 1 -- build txt index (stem -> path)
    print("Indexing text files...")
    txt_map = {}
    for d in [Path(r"G:\我的云端硬盘\金融数据挖掘\年报文本"),
              Path(r"C:\Users\jiang\OneDrive\金融数据挖掘\年报文本")]:
        if d.exists():
            for f in d.glob("*.txt"):
                if f.stem not in txt_map:
                    txt_map[f.stem] = str(f)
    print(f"  Found {len(txt_map)} txt files")

    # Step 2 -- build PDF index
    print("Indexing PDF files...")
    pdf_map = {}
    for d in [Path(r"G:\我的云端硬盘\金融数据挖掘\年报PDF"),
              Path(r"C:\Users\jiang\OneDrive\金融数据挖掘\年报PDF")]:
        if d.exists():
            for f in d.glob("*.pdf"):
                if f.stem not in pdf_map:
                    pdf_map[f.stem] = str(f)
    print(f"  Found {len(pdf_map)} PDF files")

    # Step 3 -- load download status
    print("Loading download status...")
    dl = pd.read_csv(DL_CSV, dtype=str)
    print(f"  {len(dl)} rows")

    # Build key column using vectorized string operations
    dl["_key"] = (
        dl["stock_code"].astype(str).str.strip()
        + "_"
        + dl["report_year"].astype(str).str.strip()
        + "_"
        + dl["announcement_url"].astype(str).apply(parse_ann_id)
    )

    # Fix pdf_paths using merge
    pdf_df = pd.DataFrame(list(pdf_map.items()), columns=["_key", "_pdf_path"])
    pdf_df["_key"] = pdf_df["_key"].astype(str)
    dl = dl.merge(pdf_df[["_key", "_pdf_path"]], on="_key", how="left", suffixes=("", "_fixed"))
    dl.loc[dl["_pdf_path"].notna(), "pdf_path"] = dl["_pdf_path"]
    dl = dl.drop(columns=["_pdf_path"])
    dl.to_csv(DL_CSV, index=False, encoding="utf-8-sig")
    print(f"  Download status saved")

    # Step 4 -- build extract status by merge
    print("Building extract status...")
    txt_df = pd.DataFrame(list(txt_map.items()), columns=["_key", "text_path"])
    txt_df["_key"] = txt_df["_key"].astype(str)

    # Only keep downloaded rows
    dl_match = dl[dl["status"] != "failed"].copy()

    ext = dl_match.merge(txt_df, on="_key", how="inner")
    print(f"  Matched {len(ext)} rows")

    # Drop the temp key
    ext = ext.drop(columns=["_key"])
    dl = dl.drop(columns=["_key"])

    # Mark status
    ext["status"] = "extracted"
    ext["error_type"] = ""
    ext["error_message"] = ""
    ext["text_length"] = 0  # fast default
    ext["run_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Ensure column order
    cols = [
        "stock_code", "stock_name", "report_year",
        "announcement_title", "announcement_date", "announcement_url",
        "pdf_url", "pdf_path", "text_path",
        "status", "error_type", "error_message",
        "file_size", "text_length", "run_time",
    ]
    ext = ext[[c for c in cols if c in ext.columns]]
    ext.to_csv(EXT_CSV, index=False, encoding="utf-8-sig")

    # Summary
    n_dl_ok = int((dl["status"] == "downloaded").sum())
    n_dl_fail = int((dl["status"] == "failed").sum())
    n_ext_ok = len(ext)

    gd_txt = sum(1 for v in txt_map.values() if "G:" in v)
    od_txt = sum(1 for v in txt_map.values() if "OneDrive" in v)

    print()
    print("=" * 50)
    print("STAGE 3 — FINAL RESULTS")
    print("=" * 50)
    print(f"Input links:              33,509")
    print(f"PDFs downloaded:          {n_dl_ok}")
    print(f"PDFs download-failed:     {n_dl_fail}")
    print(f"Texts extracted:          {n_ext_ok}")
    print(f"PDFs without text:        {n_dl_ok - n_ext_ok}")
    print(f"Coverage:                 {100 * n_ext_ok / max(n_dl_ok, 1):.1f}%")
    print(f"Text on GD:               {gd_txt}")
    print(f"Text on OD:               {od_txt}")
    print()


if __name__ == "__main__":
    main()
