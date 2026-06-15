"""
Stage 3: Download annual report PDFs and extract text from CNINFO.

Input:
    data/processed/full_annual_report_links_clean_merged.csv

PDF URL pattern discovered via probe:
    http://static.cninfo.com.cn/finalpage/{announcementTime-date}/{announcementId}.PDF

Outputs:
    data/raw/annual_reports_pdf/           — downloaded PDFs
    data/processed/annual_reports_text/     — extracted text files
    data/processed/annual_report_pdf_download_status.csv
    data/processed/annual_report_text_extract_status.csv
    outputs/logs/annual_report_pdf_download_errors.csv
    outputs/logs/annual_report_text_extract_errors.csv
    outputs/results/annual_report_pdf_text_quality_checks.csv

This script is resumable — completed rows are skipped unless --retry-failed is set.
"""
import argparse
import hashlib
import os
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from pandas.errors import EmptyDataError

# PDF text extraction: prefer pymupdf (fast), fall back to pdfplumber
try:
    import fitz as _fitz

    HAS_PYMUPDF = True
except ImportError:
    HAS_PYMUPDF = False

try:
    import pdfplumber as _pdfplumber

    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False

if not HAS_PYMUPDF and not HAS_PDFPLUMBER:
    print("WARNING: Neither pymupdf nor pdfplumber installed. Text extraction will be skipped.", file=sys.stderr)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
LOG_DIR = OUTPUTS_DIR / "logs"
RESULT_DIR = OUTPUTS_DIR / "results"

_DEFAULT_PDF_DIR = Path("G:/我的云端硬盘/金融数据挖掘/年报PDF")
_DEFAULT_TEXT_DIR = Path("G:/我的云端硬盘/金融数据挖掘/年报文本")

# Can be overridden via CLI args
_pdf_dir_override: Path | None = None
_text_dir_override: Path | None = None


def get_pdf_dir() -> Path:
    return _pdf_dir_override or _DEFAULT_PDF_DIR


def get_text_dir() -> Path:
    return _text_dir_override or _DEFAULT_TEXT_DIR

ANNUAL_LINKS_INPUT = PROCESSED_DIR / "full_annual_report_links_clean_merged.csv"

DOWNLOAD_STATUS_OUTPUT = PROCESSED_DIR / "annual_report_pdf_download_status.csv"
EXTRACT_STATUS_OUTPUT = PROCESSED_DIR / "annual_report_text_extract_status.csv"
DOWNLOAD_ERROR_LOG = LOG_DIR / "annual_report_pdf_download_errors.csv"
EXTRACT_ERROR_LOG = LOG_DIR / "annual_report_text_extract_errors.csv"
QUALITY_CHECKS_OUTPUT = RESULT_DIR / "annual_report_pdf_text_quality_checks.csv"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PDF_URL_TEMPLATE = "http://static.cninfo.com.cn/finalpage/{date_part}/{ann_id}.PDF"
MIN_PDF_SIZE = 30 * 1024  # 30 KB — anything smaller is likely a redirect/error
MIN_TEXT_LENGTH = 50  # characters

REQUEST_TIMEOUT = 120  # seconds — PDFs can be large
SESSION = None


def get_session():
    global SESSION
    if SESSION is None:
        SESSION = requests.Session()
        SESSION.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/131.0.0.0 Safari/537.36"
                ),
                "Accept": "application/pdf,text/html,*/*",
                "Accept-Language": "zh-CN,zh;q=0.9",
                "Referer": "http://www.cninfo.com.cn/",
            }
        )
    return SESSION


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def safe_read_csv(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, **kwargs)
    except EmptyDataError:
        return pd.DataFrame()


def parse_ann_id(url: str) -> str:
    """Extract announcementId from CNINFO detail page URL."""
    match = re.search(r"announcementId=(\d+)", str(url))
    return match.group(1) if match else ""


def date_part_from_ann_time(ann_time: str) -> str:
    """Extract date-only part from announcementTime like '2018-03-27' or '2018-03-27 00:00:00'."""
    if not ann_time:
        return ""
    return str(ann_time).strip().split(" ")[0].split("T")[0]


def build_pdf_url(announcement_url: str, announcement_date: str) -> str:
    """Build the direct PDF download URL from CNINFO detail page URL."""
    ann_id = parse_ann_id(announcement_url)
    date_part = date_part_from_ann_time(announcement_date)
    if not ann_id or not date_part:
        return ""
    return PDF_URL_TEMPLATE.format(date_part=date_part, ann_id=ann_id)


def build_pdf_filename(stock_code: str, report_year, ann_id: str) -> str:
    return f"{stock_code}_{report_year}_{ann_id}.pdf"


def build_text_filename(stock_code: str, report_year, ann_id: str) -> str:
    return f"{stock_code}_{report_year}_{ann_id}.txt"


def pdf_key_hash(stock_code: str, report_year, ann_id: str) -> str:
    """Deterministic key for dedup — use stock_code + report_year + ann_id."""
    return f"{stock_code}_{report_year}_{ann_id}"


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def download_one(row, skip_existing: bool = True) -> dict:
    """Download a single PDF. Returns a status record dict."""
    pdf_dir = get_pdf_dir()
    stock_code = str(row.get("stock_code", "")).strip()
    stock_name = str(row.get("stock_name", "")).strip()
    report_year = row.get("report_year", "")
    ann_url = str(row.get("announcement_url", "")).strip()
    ann_date = str(row.get("announcement_date", "")).strip()

    ann_id = parse_ann_id(ann_url)
    pdf_url = build_pdf_url(ann_url, ann_date)
    pdf_filename = build_pdf_filename(stock_code, report_year, ann_id)
    pdf_path = pdf_dir / pdf_filename

    base_record = {
        "stock_code": stock_code,
        "stock_name": stock_name,
        "report_year": report_year,
        "announcement_title": str(row.get("announcement_title", "")),
        "announcement_date": ann_date,
        "announcement_url": ann_url,
        "pdf_url": pdf_url,
        "pdf_path": str(pdf_path),
        "text_path": "",
        "status": "",
        "error_type": "",
        "error_message": "",
        "file_size": 0,
        "text_length": 0,
        "run_time": "",
    }

    if not pdf_url:
        base_record["status"] = "failed"
        base_record["error_type"] = "pdf_url_not_found"
        base_record["error_message"] = "Could not parse announcementId or date from URL"
        base_record["run_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return base_record

    if skip_existing and pdf_path.exists() and pdf_path.stat().st_size >= MIN_PDF_SIZE:
        base_record["status"] = "downloaded"
        base_record["file_size"] = int(pdf_path.stat().st_size)
        base_record["pdf_path"] = str(pdf_path)
        base_record["run_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return base_record

    t0 = time.time()
    run_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        session = get_session()
        r = session.get(pdf_url, timeout=REQUEST_TIMEOUT, allow_redirects=True, stream=True)
        elapsed = time.time() - t0

        if r.status_code != 200:
            base_record["status"] = "failed"
            base_record["error_type"] = "request_failed"
            base_record["error_message"] = f"HTTP {r.status_code} after {elapsed:.1f}s"
            base_record["run_time"] = run_time
            return base_record

        ct = r.headers.get("Content-Type", "")
        if "pdf" not in ct.lower() and ct:
            # Could be an error page served as non-PDF
            snippet = next(r.iter_content(500), b"")
            if not snippet.startswith(b"%PDF"):
                base_record["status"] = "failed"
                base_record["error_type"] = "not_pdf_response"
                base_record["error_message"] = f"Content-Type={ct}, body does not start with %PDF"
                base_record["run_time"] = run_time
                return base_record

        _DEFAULT_PDF_DIR.mkdir(parents=True, exist_ok=True)
        pdf_dir = get_pdf_dir()
        pdf_dir.mkdir(parents=True, exist_ok=True)
        with open(pdf_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                f.write(chunk)

        file_size = int(pdf_path.stat().st_size)
        base_record["file_size"] = file_size

        if file_size < MIN_PDF_SIZE:
            base_record["status"] = "failed"
            base_record["error_type"] = "file_too_small"
            base_record["error_message"] = f"Downloaded PDF is {file_size} bytes (< {MIN_PDF_SIZE} KB threshold)"
            base_record["run_time"] = run_time
            # Delete the too-small file
            pdf_path.unlink(missing_ok=True)
            return base_record

        # Verify PDF header
        with open(pdf_path, "rb") as f:
            header = f.read(5)
        if header != b"%PDF-":
            pdf_path.unlink(missing_ok=True)
            base_record["status"] = "failed"
            base_record["error_type"] = "not_pdf_response"
            base_record["error_message"] = f"File does not start with %PDF- header"
            base_record["run_time"] = run_time
            base_record["file_size"] = 0
            return base_record

        base_record["status"] = "downloaded"
        base_record["run_time"] = run_time
        return base_record

    except requests.Timeout:
        return {
            **base_record,
            "status": "failed",
            "error_type": "timeout",
            "error_message": f"Request timed out after {REQUEST_TIMEOUT}s",
            "run_time": run_time,
        }
    except requests.ConnectionError as e:
        return {
            **base_record,
            "status": "failed",
            "error_type": "connection_error",
            "error_message": str(e)[:500],
            "run_time": run_time,
        }
    except Exception as e:
        return {
            **base_record,
            "status": "failed",
            "error_type": "download_exception",
            "error_message": f"{type(e).__name__}: {str(e)[:500]}",
            "run_time": run_time,
        }


# ---------------------------------------------------------------------------
# Text Extraction
# ---------------------------------------------------------------------------
def extract_one(download_record: dict, skip_existing: bool = True) -> dict:
    """Extract text from a single PDF. Returns an extract-status record dict."""
    pdf_path_str = download_record.get("pdf_path", "")
    stock_code = str(download_record.get("stock_code", "")).strip()
    stock_name = str(download_record.get("stock_name", "")).strip()
    report_year = download_record.get("report_year", "")
    ann_url = str(download_record.get("announcement_url", "")).strip()
    ann_id = parse_ann_id(ann_url)

    text_dir = get_text_dir()
    text_filename = build_text_filename(stock_code, report_year, ann_id)
    text_path = text_dir / text_filename

    base_record = {
        **{k: download_record.get(k, "") for k in [
            "stock_code", "stock_name", "report_year", "announcement_title",
            "announcement_date", "announcement_url", "pdf_url",
        ]},
        "pdf_path": pdf_path_str,
        "text_path": str(text_path),
        "status": "",
        "error_type": "",
        "error_message": "",
        "file_size": int(download_record.get("file_size", 0)),
        "text_length": 0,
        "run_time": "",
    }

    if not HAS_PYMUPDF and not HAS_PDFPLUMBER:
        base_record["status"] = "failed"
        base_record["error_type"] = "no_pdf_library"
        base_record["error_message"] = "Neither pymupdf nor pdfplumber installed"
        base_record["run_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return base_record

    pdf_path = Path(pdf_path_str)
    if not pdf_path.exists():
        base_record["status"] = "failed"
        base_record["error_type"] = "pdf_file_missing"
        base_record["error_message"] = f"PDF file not found: {pdf_path_str}"
        base_record["run_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return base_record

    if skip_existing and text_path.exists():
        existing_text = text_path.read_text(encoding="utf-8", errors="ignore")
        base_record["text_length"] = len(existing_text)
        if len(existing_text) >= MIN_TEXT_LENGTH:
            base_record["status"] = "extracted"
            base_record["run_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            return base_record
        # else fall through to re-extract

    run_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        text_dir = get_text_dir()
        text_dir.mkdir(parents=True, exist_ok=True)

        if HAS_PYMUPDF:
            # pymupdf: fast C-based extraction
            text_parts = []
            doc = _fitz.open(str(pdf_path))
            for page in doc:
                text_parts.append(page.get_text())
            doc.close()
        else:
            # pdfplumber: slower but more accurate layout handling
            text_parts = []
            with _pdfplumber.open(str(pdf_path)) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)

        full_text = "\n\n".join(text_parts)
        text_path.write_text(full_text, encoding="utf-8")
        base_record["text_length"] = len(full_text)

        if not full_text.strip():
            base_record["status"] = "failed"
            base_record["error_type"] = "empty_text"
            base_record["error_message"] = "PDF parsed but produced empty text"
            base_record["run_time"] = run_time
            return base_record

        if len(full_text) < MIN_TEXT_LENGTH:
            base_record["status"] = "failed"
            base_record["error_type"] = "text_too_short"
            base_record["error_message"] = f"Extracted text is {len(full_text)} chars (< {MIN_TEXT_LENGTH})"
            base_record["run_time"] = run_time
            return base_record

        base_record["status"] = "extracted"
        base_record["run_time"] = run_time
        return base_record

    except Exception as e:
        return {
            **base_record,
            "status": "failed",
            "error_type": "pdf_parse_failed",
            "error_message": f"{type(e).__name__}: {str(e)[:500]}",
            "run_time": run_time,
        }


# ---------------------------------------------------------------------------
# Quality Checks
# ---------------------------------------------------------------------------
def run_quality_checks(
    input_links: pd.DataFrame,
    download_status: pd.DataFrame,
    extract_status: pd.DataFrame,
    download_errors: pd.DataFrame,
    extract_errors: pd.DataFrame,
) -> pd.DataFrame:
    checks = []

    # Input counts
    total_links = len(input_links)
    checks.append(("input_total_annual_report_links", total_links, "", "info", ""))

    # Download stats
    if not download_status.empty:
        dl_total = len(download_status)
        dl_success = int((download_status["status"] == "downloaded").sum())
        dl_failed = int((download_status["status"] == "failed").sum())
        checks.append(("download_attempted", dl_total, "", "info", ""))
        checks.append(("download_success", dl_success, "", "info", f"rate={dl_success/max(dl_total,1):.3f}"))
        checks.append(("download_failed", dl_failed, 0, "pass" if dl_failed == 0 else "warn", ""))

        # By year
        for year in sorted(download_status["report_year"].dropna().unique()):
            y_df = download_status[download_status["report_year"].astype(str) == str(int(float(year)))]
            y_total = len(y_df)
            y_ok = int((y_df["status"] == "downloaded").sum())
            checks.append(
                (
                    f"download_by_year_{int(float(year))}",
                    y_ok,
                    y_total,
                    "pass" if y_ok == y_total else "warn",
                    f"success_rate={y_ok/max(y_total,1):.3f}",
                )
            )

        # PDF file existence
        pdf_count = 0
        small_pdf_count = 0
        for _, row in download_status[download_status["status"] == "downloaded"].iterrows():
            pdf_path = Path(str(row["pdf_path"]))
            if pdf_path.exists():
                pdf_count += 1
                if pdf_path.stat().st_size < MIN_PDF_SIZE:
                    small_pdf_count += 1
        checks.append(("pdf_files_exist", pdf_count, dl_success, "pass" if pdf_count == dl_success else "fail", ""))
        checks.append(("pdf_files_too_small", small_pdf_count, 0, "pass" if small_pdf_count == 0 else "fail", ""))

    # Extract stats
    if not extract_status.empty:
        ext_total = len(extract_status)
        ext_ok = int((extract_status["status"] == "extracted").sum())
        ext_failed = int((extract_status["status"] == "failed").sum())
        checks.append(("extract_attempted", ext_total, "", "info", ""))
        checks.append(("extract_success", ext_ok, "", "info", f"rate={ext_ok/max(ext_total,1):.3f}"))
        checks.append(("extract_failed", ext_failed, 0, "pass" if ext_failed == 0 else "warn", ""))

        # Text existence
        txt_count = 0
        empty_txt_count = 0
        for _, row in extract_status[extract_status["status"] == "extracted"].iterrows():
            txt_path = Path(str(row["text_path"]))
            if txt_path.exists():
                txt_count += 1
                if txt_path.stat().st_size == 0:
                    empty_txt_count += 1
        checks.append(("text_files_exist", txt_count, ext_ok, "pass" if txt_count == ext_ok else "fail", ""))
        checks.append(("text_files_empty", empty_txt_count, 0, "pass" if empty_txt_count == 0 else "fail", ""))

        # By year extract
        for year in sorted(extract_status["report_year"].dropna().unique()):
            y_df = extract_status[extract_status["report_year"].astype(str) == str(int(float(year)))]
            y_total = len(y_df)
            y_ok = int((y_df["status"] == "extracted").sum())
            checks.append(
                (
                    f"extract_by_year_{int(float(year))}",
                    y_ok,
                    y_total,
                    "pass" if y_ok == y_total else "warn",
                    f"success_rate={y_ok/max(y_total,1):.3f}",
                )
            )

    # Error type breakdown
    for label, err_df in [("download", download_errors), ("extract", extract_errors)]:
        if err_df is None or err_df.empty:
            continue
        if "error_type" in err_df.columns:
            et_counts = err_df["error_type"].dropna().value_counts()
            for etype, count in et_counts.items():
                checks.append((f"{label}_error_type_{etype}", count, "", "info", ""))
        else:
            checks.append((f"{label}_error_rows", len(err_df), "", "info", "no error_type column"))

    return pd.DataFrame(checks, columns=["check_name", "actual", "expected", "status", "details"])


# ---------------------------------------------------------------------------
# Helpers for merging progress
# ---------------------------------------------------------------------------
def merge_status(old_df: pd.DataFrame, new_records: list[dict], key_cols: list[str]) -> pd.DataFrame:
    """Upsert new records into old status table, keeping the latest run_time row."""
    if not new_records:
        return old_df
    new_df = pd.DataFrame(new_records)
    if old_df.empty:
        return new_df
    combined = pd.concat([old_df, new_df], ignore_index=True)
    # Keep last occurrence for each key (latest wins)
    combined = combined.drop_duplicates(subset=key_cols, keep="last")
    return combined.sort_values(key_cols).reset_index(drop=True)


def merge_error_log(old_df: pd.DataFrame, new_records: list[dict]) -> pd.DataFrame:
    """Append new error records, keeping all errors for audit trail."""
    if not new_records:
        return old_df
    new_df = pd.DataFrame(new_records)
    if old_df.empty:
        return new_df
    return pd.concat([old_df, new_df], ignore_index=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Stage 3: Download annual report PDFs and extract text from CNINFO.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Small test: 10 PDFs from 2019
  python code/09_download_and_extract_annual_reports.py --max-files 10 --start-year 2019 --end-year 2019

  # Download-only, 100 files from 2020-2022
  python code/09_download_and_extract_annual_reports.py --max-files 100 --start-year 2020 --end-year 2022 --download-only

  # Extract text from already downloaded PDFs, 50 files
  python code/09_download_and_extract_annual_reports.py --max-files 50 --extract-only

  # Retry previously failed downloads
  python code/09_download_and_extract_annual_reports.py --retry-failed --max-files 500
        """,
    )
    parser.add_argument("--max-files", type=int, default=0, help="Max files to process (0=unlimited)")
    parser.add_argument("--start-year", type=int, default=0, help="Filter by report_year >= start-year")
    parser.add_argument("--end-year", type=int, default=0, help="Filter by report_year <= end-year")
    parser.add_argument("--sleep", type=float, default=0.5, help="Sleep seconds between downloads (default: 0.5)")
    parser.add_argument("--retry-failed", action="store_true", help="Re-download/re-extract previously failed items")
    parser.add_argument("--download-only", action="store_true", help="Only download PDFs, skip text extraction")
    parser.add_argument("--extract-only", action="store_true", help="Only extract text from existing PDFs")
    parser.add_argument("--quality-only", action="store_true", help="Only run quality checks on existing status/data")
    parser.add_argument("--pdf-dir", type=str, default="", help="Custom PDF output directory (e.g. OneDrive path)")
    parser.add_argument("--text-dir", type=str, default="", help="Custom text output directory (e.g. OneDrive path)")
    args = parser.parse_args()

    # Apply custom output directories
    if args.pdf_dir:
        global _pdf_dir_override
        _pdf_dir_override = Path(args.pdf_dir)
        print(f"PDF output: {_pdf_dir_override}")
    if args.text_dir:
        global _text_dir_override
        _text_dir_override = Path(args.text_dir)
        print(f"Text output: {_text_dir_override}")

    # -----------------------------------------------------------------------
    # Ensure directories
    # -----------------------------------------------------------------------
    _DEFAULT_PDF_DIR.mkdir(parents=True, exist_ok=True)
    get_pdf_dir().mkdir(parents=True, exist_ok=True)
    _DEFAULT_TEXT_DIR.mkdir(parents=True, exist_ok=True)
    get_text_dir().mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Load input
    # -----------------------------------------------------------------------
    if not ANNUAL_LINKS_INPUT.exists():
        print(f"ERROR: Input file not found: {ANNUAL_LINKS_INPUT}")
        sys.exit(1)

    input_df = pd.read_csv(ANNUAL_LINKS_INPUT, dtype=str)
    print(f"Loaded {len(input_df)} annual report links from {ANNUAL_LINKS_INPUT}")

    # Filter by year
    if args.start_year:
        input_df = input_df[input_df["report_year"].astype(int) >= args.start_year]
        print(f"  After start_year >= {args.start_year}: {len(input_df)}")
    if args.end_year:
        input_df = input_df[input_df["report_year"].astype(int) <= args.end_year]
        print(f"  After end_year <= {args.end_year}: {len(input_df)}")

    if not args.extract_only and not args.quality_only:
        print(f"Report year distribution:\n{input_df['report_year'].value_counts().sort_index().to_string()}")

    # Limit files
    if args.max_files and args.max_files > 0:
        input_df = input_df.head(args.max_files)
        print(f"  After --max-files {args.max_files}: {len(input_df)}")

    if input_df.empty:
        print("No records to process after filtering.")
        return

    # -----------------------------------------------------------------------
    # Quality-only mode
    # -----------------------------------------------------------------------
    if args.quality_only:
        print("\n=== Quality checks only ===")
        dl_status = safe_read_csv(DOWNLOAD_STATUS_OUTPUT, dtype=str)
        ext_status = safe_read_csv(EXTRACT_STATUS_OUTPUT, dtype=str)
        dl_errors = safe_read_csv(DOWNLOAD_ERROR_LOG, dtype=str)
        ext_errors = safe_read_csv(EXTRACT_ERROR_LOG, dtype=str)
        quality = run_quality_checks(
            safe_read_csv(ANNUAL_LINKS_INPUT, dtype=str),
            dl_status, ext_status, dl_errors, ext_errors,
        )
        quality.to_csv(QUALITY_CHECKS_OUTPUT, index=False, encoding="utf-8-sig")
        print(quality.to_string(index=False))
        return

    # -----------------------------------------------------------------------
    # Load existing status
    # -----------------------------------------------------------------------
    existing_dl_status = safe_read_csv(DOWNLOAD_STATUS_OUTPUT, dtype=str)
    existing_ext_status = safe_read_csv(EXTRACT_STATUS_OUTPUT, dtype=str)
    existing_dl_errors = safe_read_csv(DOWNLOAD_ERROR_LOG, dtype=str)
    existing_ext_errors = safe_read_csv(EXTRACT_ERROR_LOG, dtype=str)

    # Build completed-set lookups for skip
    completed_dl_keys = set()
    if not existing_dl_status.empty and not args.retry_failed:
        ok = existing_dl_status[existing_dl_status["status"] == "downloaded"]
        for _, row in ok.iterrows():
            ann_id = parse_ann_id(str(row.get("announcement_url", "")))
            completed_dl_keys.add(pdf_key_hash(
                str(row.get("stock_code", "")).strip(),
                row.get("report_year", ""),
                ann_id,
            ))

    completed_ext_keys = set()
    if not existing_ext_status.empty and not args.retry_failed:
        ok = existing_ext_status[existing_ext_status["status"] == "extracted"]
        for _, row in ok.iterrows():
            ann_id = parse_ann_id(str(row.get("announcement_url", "")))
            completed_ext_keys.add(pdf_key_hash(
                str(row.get("stock_code", "")).strip(),
                row.get("report_year", ""),
                ann_id,
            ))

    # -----------------------------------------------------------------------
    # Download phase
    # -----------------------------------------------------------------------
    download_records = []
    download_error_records = []

    if not args.extract_only:
        print(f"\n=== Downloading PDFs ===")
        print(f"  Already completed: {len(completed_dl_keys)}")
        pending = input_df.copy()
        if not args.retry_failed and completed_dl_keys:
            mask = pending.apply(
                lambda r: pdf_key_hash(
                    str(r["stock_code"]).strip(),
                    r["report_year"],
                    parse_ann_id(str(r.get("announcement_url", ""))),
                ) not in completed_dl_keys,
                axis=1,
            )
            pending = pending[mask]
        print(f"  To download: {len(pending)}")

        for i, (_, row) in enumerate(pending.iterrows()):
            result = download_one(row, skip_existing=not args.retry_failed)
            download_records.append(result)

            if result["status"] == "failed":
                download_error_records.append(result)
                status_mark = "FAIL"
            else:
                status_mark = "OK"

            if (i + 1) % 10 == 0 or i == 0 or i == len(pending) - 1:
                print(
                    f"  [{i+1}/{len(pending)}] {status_mark} "
                    f"{result['stock_code']} {result['report_year']} "
                    f"({result.get('file_size', 0)} bytes)"
                )

            if args.sleep > 0 and i < len(pending) - 1:
                time.sleep(args.sleep)

        # Merge & save download status
        dl_key_cols = ["stock_code", "report_year", "pdf_url"]
        merged_dl = merge_status(existing_dl_status, download_records, dl_key_cols)
        merged_dl.to_csv(DOWNLOAD_STATUS_OUTPUT, index=False, encoding="utf-8-sig")
        merged_dl_errors = merge_error_log(existing_dl_errors, download_error_records)
        merged_dl_errors.to_csv(DOWNLOAD_ERROR_LOG, index=False, encoding="utf-8-sig")

        dl_ok = int(merged_dl["status"].str.contains("downloaded").sum()) if not merged_dl.empty else 0
        dl_fail = int((merged_dl["status"] == "failed").sum()) if not merged_dl.empty else 0
        print(f"\nDownload summary: {dl_ok} OK, {dl_fail} failed (cumulative)")

    # -----------------------------------------------------------------------
    # Extract phase
    # -----------------------------------------------------------------------
    if not args.download_only and HAS_PDFPLUMBER:
        print(f"\n=== Extracting text from PDFs ===")
        print(f"  Already completed: {len(completed_ext_keys)}")

        # Build worklist from download status — only process downloaded files
        dl_status = safe_read_csv(DOWNLOAD_STATUS_OUTPUT, dtype=str)
        if dl_status.empty:
            print("  No download status found. Run download first.")
        else:
            to_extract = dl_status[dl_status["status"] == "downloaded"].copy()
            if not args.retry_failed and completed_ext_keys:
                mask = to_extract.apply(
                    lambda r: pdf_key_hash(
                        str(r["stock_code"]).strip(),
                        r["report_year"],
                        parse_ann_id(str(r.get("announcement_url", ""))),
                    ) not in completed_ext_keys,
                    axis=1,
                )
                to_extract = to_extract[mask]
            print(f"  To extract: {len(to_extract)}")

            extract_records = []
            extract_error_records = []

            for i, (_, row) in enumerate(to_extract.iterrows()):
                result = extract_one(row.to_dict(), skip_existing=not args.retry_failed)
                extract_records.append(result)

                if result["status"] == "failed":
                    extract_error_records.append(result)
                    status_mark = "FAIL"
                else:
                    status_mark = "OK"

                if (i + 1) % 50 == 0 or i == len(to_extract) - 1:
                    # Save extract status incrementally every 50 records
                    ext_key_cols = ["stock_code", "report_year", "pdf_url"]
                    merged_ext = merge_status(existing_ext_status, extract_records, ext_key_cols)
                    merged_ext.to_csv(EXTRACT_STATUS_OUTPUT, index=False, encoding="utf-8-sig")
                    merged_ext_errors = merge_error_log(existing_ext_errors, extract_error_records)
                    merged_ext_errors.to_csv(EXTRACT_ERROR_LOG, index=False, encoding="utf-8-sig")

                if (i + 1) % 10 == 0 or i == 0 or i == len(to_extract) - 1:
                    print(
                        f"  [{i+1}/{len(to_extract)}] {status_mark} "
                        f"{result['stock_code']} {result['report_year']} "
                        f"text={result.get('text_length', 0)} chars"
                    )

            # Final save at end
            ext_key_cols = ["stock_code", "report_year", "pdf_url"]
            merged_ext = merge_status(existing_ext_status, extract_records, ext_key_cols)
            merged_ext.to_csv(EXTRACT_STATUS_OUTPUT, index=False, encoding="utf-8-sig")
            merged_ext_errors = merge_error_log(existing_ext_errors, extract_error_records)
            merged_ext_errors.to_csv(EXTRACT_ERROR_LOG, index=False, encoding="utf-8-sig")

            ext_ok = int(merged_ext["status"].str.contains("extracted").sum()) if not merged_ext.empty else 0
            ext_fail = int((merged_ext["status"] == "failed").sum()) if not merged_ext.empty else 0
            print(f"\nExtract summary: {ext_ok} OK, {ext_fail} failed (cumulative)")

    elif not args.download_only and not (HAS_PYMUPDF or HAS_PDFPLUMBER):
        print("\nSKIPPED text extraction: neither pymupdf nor pdfplumber available.")

    # -----------------------------------------------------------------------
    # Quality Checks
    # -----------------------------------------------------------------------
    print("\n=== Quality checks ===")
    final_dl_status = safe_read_csv(DOWNLOAD_STATUS_OUTPUT, dtype=str)
    final_ext_status = safe_read_csv(EXTRACT_STATUS_OUTPUT, dtype=str)
    final_dl_errors = safe_read_csv(DOWNLOAD_ERROR_LOG, dtype=str)
    final_ext_errors = safe_read_csv(EXTRACT_ERROR_LOG, dtype=str)

    quality = run_quality_checks(
        safe_read_csv(ANNUAL_LINKS_INPUT, dtype=str),
        final_dl_status, final_ext_status,
        final_dl_errors, final_ext_errors,
    )
    quality.to_csv(QUALITY_CHECKS_OUTPUT, index=False, encoding="utf-8-sig")
    print(quality.to_string(index=False))
    print(f"\nQuality checks saved to: {QUALITY_CHECKS_OUTPUT}")

    print("\nStage 3 run complete.")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        (LOG_DIR / "stage3_fatal_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
