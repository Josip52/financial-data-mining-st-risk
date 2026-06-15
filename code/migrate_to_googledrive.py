"""
(1) Move existing 9896 txt files + any remaining PDFs from OneDrive → Google Drive
(2) Rebuild extract status table from Google Drive text files
(3) Update download status paths
"""
import re, shutil, sys, time
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJ = Path(r"C:\Users\jiang\Desktop\金融数据挖掘 期末作业")
OD_PDF = Path(r"C:\Users\jiang\OneDrive\金融数据挖掘\年报PDF")
OD_TXT = Path(r"C:\Users\jiang\OneDrive\金融数据挖掘\年报文本")
GD_PDF = Path(r"G:\我的云端硬盘\金融数据挖掘\年报PDF")
GD_TXT = Path(r"G:\我的云端硬盘\金融数据挖掘\年报文本")
DL_STATUS = PROJ / "data/processed/annual_report_pdf_download_status.csv"
EXT_STATUS = PROJ / "data/processed/annual_report_text_extract_status.csv"

TXTS_ONLY = "--txts-only" in sys.argv
DRY_RUN = "--dry-run" in sys.argv
BATCH = 500

def ai(url):
    m = re.search(r"announcementId=(\d+)", str(url))
    return m.group(1) if m else ""

def key(row):
    return f"{row.get('stock_code','')}_{row.get('report_year','')}_{ai(row.get('announcement_url',''))}"

# ------------------------------------------------------------
# Step 1 — move txts (fast, ~2 GB)
# ------------------------------------------------------------
def move_txts():
    srcs = sorted(OD_TXT.glob("*.txt")) if OD_TXT.exists() else []
    already = {f.name for f in GD_TXT.glob("*.txt")} if GD_TXT.exists() else set()
    todo = [f for f in srcs if f.name not in already]
    print(f"TXTs: {len(srcs)} OD, {len(already)} already GD, {len(todo)} to move")
    if not todo:
        return
    if DRY_RUN:
        print("[DRY] skip")
        return
    ok = err = 0
    t0 = time.time()
    for i, src in enumerate(todo):
        dst = GD_TXT / src.name
        try:
            shutil.copy2(src, dst)
            src.unlink()
            ok += 1
        except Exception as e:
            err += 1
            if err <= 5:
                print(f"  FAIL {src.name}: {e}")
        if (i + 1) % BATCH == 0:
            print(f"  txt {ok}/{i+1} (err {err})")
    print(f"TXTs done: {ok} ok, {err} fail, {time.time()-t0:.0f}s")

# ------------------------------------------------------------
# Step 2 — move remaining PDFs (only non-overlapping ones)
# ------------------------------------------------------------
def move_pdfs():
    srcs = sorted(OD_PDF.glob("*.pdf")) if OD_PDF.exists() else []
    already = {f.name for f in GD_PDF.glob("*.pdf")} if GD_PDF.exists() else set()
    todo = [f for f in srcs if f.name not in already]
    print(f"PDFs: {len(srcs)} OD, {len(already)} already GD, {len(todo)} to move")
    if not todo:
        return
    if DRY_RUN:
        print("[DRY] skip")
        return
    ok = err = 0
    t0 = time.time()
    for i, src in enumerate(todo):
        dst = GD_PDF / src.name
        try:
            shutil.copy2(src, dst)
            src.unlink()
            ok += 1
        except Exception as e:
            err += 1
            if err <= 5:
                print(f"  FAIL {src.name}: {e}")
        if (i + 1) % BATCH == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            eta = (len(todo) - i - 1) / rate if rate > 0 else 0
            print(f"  pdf {ok}/{i+1} (err {err})  {rate:.0f}/min  ETA {eta/60:.0f}min")
    print(f"PDFs done: {ok} ok, {err} fail, {time.time()-t0:.0f}s")

# ------------------------------------------------------------
# Step 3 — rebuild extract status from Google Drive txt files
# ------------------------------------------------------------
def rebuild():
    dl = pd.read_csv(DL_STATUS, dtype=str)
    tfs = {f.stem: f for f in GD_TXT.glob("*.txt")}
    print(f"Rebuild extract: {len(dl)} dl rows, {len(tfs)} GD texts")
    recs = []
    for _, r in dl.iterrows():
        k = f"{str(r.get('stock_code','')).strip()}_{r.get('report_year','')}_{ai(r.get('announcement_url',''))}"
        if k in tfs:
            tp = tfs[k]
            recs.append({
                "stock_code": str(r.get("stock_code","")).strip(),
                "stock_name": str(r.get("stock_name","")),
                "report_year": r.get("report_year",""),
                "announcement_title": str(r.get("announcement_title","")),
                "announcement_date": str(r.get("announcement_date","")),
                "announcement_url": str(r.get("announcement_url","")),
                "pdf_url": str(r.get("pdf_url","")),
                "pdf_path": str(GD_PDF / f"{k}.pdf"),
                "text_path": str(tp),
                "status": "extracted",
                "error_type": "",
                "error_message": "",
                "file_size": int(r.get("file_size", 0)),
                "text_length": tp.stat().st_size,
                "run_time": datetime.fromtimestamp(tp.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            })
    new = pd.DataFrame(recs)
    # keep old failures
    old = pd.read_csv(EXT_STATUS, dtype=str) if EXT_STATUS.exists() else pd.DataFrame()
    if not old.empty:
        oldf = old[old["status"] == "failed"]
        if not oldf.empty:
            new = pd.concat([new, oldf], ignore_index=True)
            new = new.drop_duplicates(["stock_code","report_year","pdf_url"], keep="first")
    if not DRY_RUN:
        new.to_csv(EXT_STATUS, index=False, encoding="utf-8-sig")
    print(f"  saved {len(new)} rows to extract status")

    # update dl paths to GD
    upd = 0
    for i, r in dl.iterrows():
        k = f"{str(r.get('stock_code','')).strip()}_{r.get('report_year','')}_{ai(r.get('announcement_url',''))}"
        gdp = GD_PDF / f"{k}.pdf"
        if gdp.exists() and str(r.get("pdf_path","")) != str(gdp):
            dl.at[i, "pdf_path"] = str(gdp)
            upd += 1
    if not DRY_RUN:
        dl.to_csv(DL_STATUS, index=False, encoding="utf-8-sig")
    print(f"  updated {upd} pdf_path entries")

def main():
    GD_PDF.mkdir(parents=True, exist_ok=True)
    GD_TXT.mkdir(parents=True, exist_ok=True)

    print("=== Step 1: Move TXTs ===")
    move_txts()
    print()

    if TXTS_ONLY:
        print("--txts-only: skipping PDF migration")
    else:
        print("=== Step 2: Move PDFs ===")
        move_pdfs()
        print()

    print("=== Step 3: Rebuild status ===")
    rebuild()
    print()

    gdp = len(list(GD_PDF.glob("*.pdf")))
    gdt = len(list(GD_TXT.glob("*.txt")))
    odp = len(list(OD_PDF.glob("*.pdf"))) if OD_PDF.exists() else 0
    odt = len(list(OD_TXT.glob("*.txt"))) if OD_TXT.exists() else 0
    print(f"=== Final ===")
    print(f"GD: {gdp} PDFs, {gdt} TXTs")
    print(f"OD remaining: {odp} PDFs, {odt} TXTs")
    print(f"To extract remaining: {gdp - gdt}")

if __name__ == "__main__":
    main()
