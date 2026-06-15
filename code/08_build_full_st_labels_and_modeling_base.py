"""
Build full-universe ST labels and a base modeling dataset.

Inputs are the already-merged full CNINFO outputs. This script does not fetch
new data and does not overwrite full_*_merged files.
"""
import re
from pathlib import Path

import pandas as pd
from pandas.errors import EmptyDataError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULT_DIR = PROJECT_ROOT / "outputs" / "results"
DOCS_DIR = PROJECT_ROOT / "docs"

LABEL_YEARS = list(range(2019, 2025))

ST_EVIDENCE_OUTPUT = PROCESSED_DIR / "st_label_evidence_full.csv"
ST_LABEL_OUTPUT = PROCESSED_DIR / "st_label_yearly_full.csv"
MODELING_OUTPUT = PROCESSED_DIR / "modeling_dataset_base.csv"
ST_QUALITY_OUTPUT = RESULT_DIR / "st_label_full_quality_checks.csv"
MODELING_QUALITY_OUTPUT = RESULT_DIR / "modeling_dataset_base_quality_checks.csv"

RISK_INPUT = PROCESSED_DIR / "full_risk_warning_announcements_merged.csv"
STOCK_INPUT = PROCESSED_DIR / "stock_universe_clean.csv"
FINANCIAL_INPUT = PROCESSED_DIR / "financial_statements_wide_clean.csv"
CODE_MAPPING_INPUT = PROCESSED_DIR / "full_cninfo_stock_code_mapping.csv"
LEGACY_EVIDENCE_INPUT = PROCESSED_DIR / "st_label_evidence.csv"
NAME_CHANGE_INPUTS = [
    PROCESSED_DIR / "name_change_records_batch.csv",
    PROCESSED_DIR / "sample_20_name_change_records.csv",
]

ST_NAME_PATTERN = re.compile(r"(^|\*)ST", re.IGNORECASE)
RISK_WORD_PATTERN = re.compile(r"风险警示|退市风险|其他风险|特别处理|ST|终止上市|退市")
POSITIVE_ACTION_PATTERN = re.compile(r"被实施|被实行|实施|实行|叠加|继续实施|股票简称.*ST|终止上市|退市整理")
REVOCATION_PATTERN = re.compile(r"撤销|取消|申请撤销|解除")
APPLY_REVOKE_ONLY_PATTERN = re.compile(r"申请撤销")


def normalize_code(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip().split(".")[0]
    return text.zfill(6) if text else ""


def normalize_name(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).replace(" ", "").replace("Ａ", "A").strip()


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, **kwargs)
    except EmptyDataError:
        return pd.DataFrame()


def parse_year(value):
    match = re.search(r"(20\d{2})", str(value))
    return int(match.group(1)) if match else None


def is_current_st_name(name: str) -> bool:
    return bool(ST_NAME_PATTERN.search(normalize_name(name).upper()))


def classify_announcement(title: str) -> str:
    text = str(title).replace(" ", "").upper()
    has_risk_word = bool(RISK_WORD_PATTERN.search(text))
    has_positive_action = bool(POSITIVE_ACTION_PATTERN.search(text))
    has_revocation = bool(REVOCATION_PATTERN.search(text))
    is_apply_revoke_only = bool(APPLY_REVOKE_ONLY_PATTERN.search(text)) and not has_positive_action

    if has_revocation and not has_positive_action:
        return "revocation"
    if has_risk_word and has_positive_action and not is_apply_revoke_only:
        return "positive_event"
    if has_risk_word and not is_apply_revoke_only:
        return "risk_reference"
    return "not_label_evidence"


def load_model_universe() -> pd.DataFrame:
    stock = read_csv(STOCK_INPUT, dtype={"stock_code": str})
    stock["stock_code"] = stock["stock_code"].map(normalize_code)
    stock["stock_name"] = stock["stock_name"].map(normalize_name)
    if "is_model_universe" in stock.columns:
        stock = stock[stock["is_model_universe"].astype(str) == "1"].copy()
    return stock.drop_duplicates("stock_code").sort_values("stock_code").reset_index(drop=True)


def load_risk_announcements(model_codes: set[str]) -> pd.DataFrame:
    risk = read_csv(RISK_INPUT, dtype=str)
    if risk.empty:
        return risk
    risk["stock_code"] = risk["stock_code"].map(normalize_code)
    risk["stock_name"] = risk["stock_name"].map(normalize_name)
    risk["cninfo_stock_code"] = risk.get("cninfo_stock_code", "").map(normalize_code)
    risk["event_year"] = risk["announcement_date"].map(parse_year)
    risk["event_type"] = risk["announcement_title"].map(classify_announcement)
    risk = risk[risk["stock_code"].isin(model_codes)].copy()
    risk = risk[risk["event_year"].isin(LABEL_YEARS)].copy()
    return risk.sort_values(["stock_code", "event_year", "announcement_date", "announcement_title"])


def load_name_change_evidence(model_codes: set[str]) -> pd.DataFrame:
    frames = []
    for path in NAME_CHANGE_INPUTS:
        df = read_csv(path, dtype=str)
        if df.empty or "stock_code" not in df.columns:
            continue
        df["stock_code"] = df["stock_code"].map(normalize_code)
        df = df[df["stock_code"].isin(model_codes)].copy()
        if "raw_record" not in df.columns:
            text_cols = [col for col in df.columns if col not in {"stock_code"}]
            df["raw_record"] = df[text_cols].astype(str).agg(" ".join, axis=1)
        df["contains_st"] = df.get("contains_st", df["raw_record"].str.upper().str.contains("ST", regex=False)).astype(str)
        df = df[df["contains_st"].isin(["1", "True", "true"])].copy()
        if df.empty:
            continue
        df["label_year"] = df["raw_record"].map(parse_year)
        df = df[df["label_year"].isin(LABEL_YEARS)].copy()
        if df.empty:
            continue
        df["evidence_type"] = "name_change_contains_st"
        df["evidence_title"] = df["raw_record"]
        df["evidence_date"] = ""
        df["evidence_source"] = df.get("source", "akshare_stock_info_change_name")
        df["announcement_url"] = ""
        frames.append(df[["stock_code", "label_year", "evidence_type", "evidence_title", "evidence_date", "evidence_source", "announcement_url"]])
    if not frames:
        return pd.DataFrame(columns=["stock_code", "label_year", "evidence_type", "evidence_title", "evidence_date", "evidence_source", "announcement_url"])
    return pd.concat(frames, ignore_index=True).drop_duplicates()


def build_direct_event_evidence(risk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in risk.iterrows():
        event_type = row["event_type"]
        if event_type not in {"positive_event", "risk_reference", "revocation"}:
            continue
        rows.append(
            {
                "stock_code": row["stock_code"],
                "stock_name": row["stock_name"],
                "label_year": int(row["event_year"]),
                "evidence_type": f"cninfo_{event_type}",
                "evidence_title": row["announcement_title"],
                "evidence_date": row["announcement_date"],
                "evidence_source": row.get("source", "cninfo_via_akshare_full_crawl"),
                "announcement_url": row.get("announcement_url", ""),
                "cninfo_stock_code": row.get("cninfo_stock_code", ""),
                "is_positive_label_evidence": int(event_type != "revocation"),
                "notes": "direct CNINFO special-treatment announcement",
            }
        )
    return pd.DataFrame(rows)


def years_active_from_events(company_events: pd.DataFrame) -> dict[int, list[dict]]:
    active = {year: [] for year in LABEL_YEARS}
    positive = company_events[company_events["event_type"].isin(["positive_event", "risk_reference"])].copy()
    revocations = company_events[company_events["event_type"] == "revocation"].copy()
    positive_years = sorted(positive["event_year"].dropna().astype(int).unique().tolist())
    revocation_years = sorted(revocations["event_year"].dropna().astype(int).unique().tolist())

    for start_year in positive_years:
        stop_candidates = [year for year in revocation_years if year >= start_year]
        end_year = min(stop_candidates) if stop_candidates else max(LABEL_YEARS)
        for year in LABEL_YEARS:
            if start_year <= year <= end_year:
                source_rows = positive[positive["event_year"].astype(int) == start_year]
                active[year].extend(source_rows.to_dict("records"))

    # A revocation in a year can prove the stock was still under warning before
    # the revocation date, but it is not treated as a new implementation event.
    for revoke_year in revocation_years:
        if revoke_year in LABEL_YEARS and not active[revoke_year]:
            source_rows = revocations[revocations["event_year"].astype(int) == revoke_year]
            for record in source_rows.to_dict("records"):
                record = record.copy()
                record["event_type"] = "revocation_prior_status"
                active[revoke_year].append(record)
    return active


def build_labels_and_evidence(model_universe: pd.DataFrame, risk: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    direct_evidence = build_direct_event_evidence(risk)
    name_evidence = load_name_change_evidence(set(model_universe["stock_code"]))

    evidence_rows = []
    for stock_code, events in risk.groupby("stock_code"):
        active = years_active_from_events(events)
        for label_year, source_events in active.items():
            for event in source_events:
                event_type = event["event_type"]
                evidence_rows.append(
                    {
                        "stock_code": stock_code,
                        "stock_name": normalize_name(event.get("stock_name", "")),
                        "label_year": label_year,
                        "evidence_type": "cninfo_active_period_from_prior_announcement"
                        if int(event["event_year"]) != label_year
                        else f"cninfo_{event_type}",
                        "evidence_title": event.get("announcement_title", ""),
                        "evidence_date": event.get("announcement_date", ""),
                        "evidence_source": event.get("source", "cninfo_via_akshare_full_crawl"),
                        "announcement_url": event.get("announcement_url", ""),
                        "cninfo_stock_code": event.get("cninfo_stock_code", ""),
                        "is_positive_label_evidence": 1,
                        "notes": "annual label evidence; revocation rows only prove prior warning status within the year",
                    }
                )

    for _, stock in model_universe.iterrows():
        if is_current_st_name(stock["stock_name"]) or str(stock.get("is_current_st_name", "")) == "1":
            evidence_rows.append(
                {
                    "stock_code": stock["stock_code"],
                    "stock_name": stock["stock_name"],
                    "label_year": max(LABEL_YEARS),
                    "evidence_type": "current_stock_name_contains_st",
                    "evidence_title": stock.get("stock_name_raw", stock["stock_name"]),
                    "evidence_date": "",
                    "evidence_source": "stock_universe_clean_current_name",
                    "announcement_url": "",
                    "cninfo_stock_code": "",
                    "is_positive_label_evidence": 1,
                    "notes": "current stock abbreviation contains ST; only used for the latest label year",
                }
            )

    for _, row in name_evidence.iterrows():
        evidence_rows.append(
            {
                "stock_code": row["stock_code"],
                "stock_name": "",
                "label_year": int(row["label_year"]),
                "evidence_type": row["evidence_type"],
                "evidence_title": row["evidence_title"],
                "evidence_date": row["evidence_date"],
                "evidence_source": row["evidence_source"],
                "announcement_url": row["announcement_url"],
                "cninfo_stock_code": "",
                "is_positive_label_evidence": 1,
                "notes": "historical name-change evidence with parsed year",
            }
        )

    evidence = pd.DataFrame(evidence_rows)
    if evidence.empty:
        evidence = pd.DataFrame(
            columns=[
                "stock_code",
                "stock_name",
                "label_year",
                "evidence_type",
                "evidence_title",
                "evidence_date",
                "evidence_source",
                "announcement_url",
                "cninfo_stock_code",
                "is_positive_label_evidence",
                "notes",
            ]
        )
    else:
        evidence["stock_code"] = evidence["stock_code"].map(normalize_code)
        evidence["stock_name"] = evidence["stock_name"].map(normalize_name)
        evidence = evidence.drop_duplicates(
            ["stock_code", "label_year", "evidence_type", "evidence_title", "evidence_date", "announcement_url"]
        )

    if not direct_evidence.empty:
        direct_reference = direct_evidence.copy()
        direct_reference["notes"] = "event reference row; positive labels use annualized evidence rows"
        direct_reference["is_positive_label_evidence"] = direct_reference["is_positive_label_evidence"].astype(int)
        evidence = pd.concat([evidence, direct_reference], ignore_index=True).drop_duplicates(
            ["stock_code", "label_year", "evidence_type", "evidence_title", "evidence_date", "announcement_url"]
        )

    evidence = evidence.merge(
        model_universe[["stock_code", "stock_name"]].rename(columns={"stock_name": "model_stock_name"}),
        on="stock_code",
        how="left",
    )
    evidence["stock_name"] = evidence["stock_name"].where(evidence["stock_name"].astype(str) != "", evidence["model_stock_name"])
    evidence = evidence.drop(columns=["model_stock_name"])
    evidence = evidence.sort_values(["stock_code", "label_year", "evidence_type", "evidence_date"]).reset_index(drop=True)

    label_grid = model_universe[["stock_code", "stock_name"]].assign(_key=1).merge(
        pd.DataFrame({"label_year": LABEL_YEARS, "_key": 1}), on="_key"
    )
    label_grid = label_grid.drop(columns="_key")

    positive_evidence = evidence[evidence["is_positive_label_evidence"].astype(int) == 1].copy()
    grouped = (
        positive_evidence.groupby(["stock_code", "label_year"])
        .agg(
            label_evidence_count=("evidence_title", "size"),
            evidence_type=("evidence_type", lambda x: ";".join(sorted(set(map(str, x))))),
            evidence_title=("evidence_title", lambda x: " || ".join(pd.Series(x).astype(str).drop_duplicates().head(3))),
            evidence_date=("evidence_date", lambda x: " || ".join(pd.Series(x).astype(str).drop_duplicates().head(3))),
            evidence_source=("evidence_source", lambda x: ";".join(sorted(set(map(str, x))))),
            announcement_url=("announcement_url", lambda x: " || ".join(pd.Series(x).astype(str).drop_duplicates().head(3))),
        )
        .reset_index()
    )

    labels = label_grid.merge(grouped, on=["stock_code", "label_year"], how="left")
    labels["is_st"] = labels["label_evidence_count"].notna().astype(int)
    labels["label_evidence_count"] = labels["label_evidence_count"].fillna(0).astype(int)
    fill_cols = ["evidence_type", "evidence_title", "evidence_date", "evidence_source", "announcement_url"]
    labels[fill_cols] = labels[fill_cols].fillna("")
    labels["feature_year"] = labels["label_year"] - 1
    labels = labels[
        [
            "stock_code",
            "stock_name",
            "label_year",
            "feature_year",
            "is_st",
            "label_evidence_count",
            "evidence_type",
            "evidence_title",
            "evidence_date",
            "evidence_source",
            "announcement_url",
        ]
    ].sort_values(["stock_code", "label_year"])
    return labels.reset_index(drop=True), evidence


def build_modeling_dataset(labels: pd.DataFrame) -> pd.DataFrame:
    financial = read_csv(FINANCIAL_INPUT, dtype={"stock_code": str})
    if financial.empty:
        return labels.copy()
    financial["stock_code"] = financial["stock_code"].map(normalize_code)
    financial["feature_year"] = pd.to_numeric(financial["feature_year"], errors="coerce").astype("Int64")
    financial = financial.drop_duplicates(["stock_code", "feature_year"], keep="last")
    financial_features = financial.drop(columns=["stock_name"], errors="ignore")
    modeling = labels.merge(financial_features, on=["stock_code", "feature_year"], how="left", suffixes=("", "_financial"))
    leading = [
        "stock_code",
        "stock_name",
        "label_year",
        "feature_year",
        "is_st",
        "label_evidence_count",
        "evidence_type",
        "evidence_title",
        "evidence_date",
        "evidence_source",
        "announcement_url",
    ]
    remaining = [col for col in modeling.columns if col not in leading]
    return modeling[leading + remaining].sort_values(["stock_code", "label_year"]).reset_index(drop=True)


def build_st_quality(model_universe: pd.DataFrame, labels: pd.DataFrame, evidence: pd.DataFrame, risk: pd.DataFrame) -> pd.DataFrame:
    expected_rows = len(model_universe) * len(LABEL_YEARS)
    positive = labels[labels["is_st"] == 1]
    checks = [
        ("expected_stock_year_coverage", len(labels), expected_rows, "pass" if len(labels) == expected_rows else "fail", ""),
        ("model_universe_companies", len(model_universe), 5438, "pass" if len(model_universe) == 5438 else "warn", ""),
        ("unique_stock_year_key", int(labels.duplicated(["stock_code", "label_year"]).sum()), 0, "pass" if labels.duplicated(["stock_code", "label_year"]).sum() == 0 else "fail", ""),
        ("positive_labels_have_evidence", int((positive["label_evidence_count"] <= 0).sum()), 0, "pass" if (positive["label_evidence_count"] <= 0).sum() == 0 else "fail", ""),
        ("label_year_range", ",".join(map(str, sorted(labels["label_year"].unique()))), "2019,2020,2021,2022,2023,2024", "pass" if sorted(labels["label_year"].unique()) == LABEL_YEARS else "fail", ""),
        ("full_risk_announcement_rows_used", len(risk), "", "info", ""),
        ("positive_label_rows", int(labels["is_st"].sum()), "", "info", ""),
        ("evidence_rows", len(evidence), "", "info", ""),
    ]
    rows = [
        {"check_name": name, "actual": actual, "expected": expected, "status": status, "details": details}
        for name, actual, expected, status, details in checks
    ]
    by_year = labels.groupby("label_year")["is_st"].agg(["sum", "count"]).reset_index()
    for _, row in by_year.iterrows():
        rows.append(
            {
                "check_name": "positive_negative_by_year",
                "actual": int(row["sum"]),
                "expected": "",
                "status": "info",
                "details": f"label_year={int(row['label_year'])}; positive={int(row['sum'])}; negative={int(row['count'] - row['sum'])}; total={int(row['count'])}",
            }
        )
    evidence_type_counts = evidence["evidence_type"].value_counts(dropna=False).reset_index()
    for _, row in evidence_type_counts.iterrows():
        rows.append(
            {
                "check_name": "evidence_type_count",
                "actual": int(row["count"]),
                "expected": "",
                "status": "info",
                "details": f"evidence_type={row['evidence_type']}",
            }
        )
    return pd.DataFrame(rows)


def build_modeling_quality(modeling: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "check_name": "modeling_rows",
            "field": "",
            "actual": len(modeling),
            "expected": len(LABEL_YEARS) * modeling["stock_code"].nunique(),
            "status": "pass" if len(modeling) == len(LABEL_YEARS) * modeling["stock_code"].nunique() else "warn",
            "details": "",
        },
        {
            "check_name": "duplicate_stock_label_year",
            "field": "",
            "actual": int(modeling.duplicated(["stock_code", "label_year"]).sum()),
            "expected": 0,
            "status": "pass" if modeling.duplicated(["stock_code", "label_year"]).sum() == 0 else "fail",
            "details": "",
        },
    ]
    by_year = modeling.groupby("label_year")["is_st"].agg(["sum", "count"]).reset_index()
    for _, row in by_year.iterrows():
        rows.append(
            {
                "check_name": "positive_negative_by_year",
                "field": "is_st",
                "actual": int(row["sum"]),
                "expected": "",
                "status": "info",
                "details": f"label_year={int(row['label_year'])}; positive={int(row['sum'])}; negative={int(row['count'] - row['sum'])}; total={int(row['count'])}",
            }
        )

    label_metadata = {
        "stock_code",
        "stock_name",
        "label_year",
        "feature_year",
        "is_st",
        "label_evidence_count",
        "evidence_type",
        "evidence_title",
        "evidence_date",
        "evidence_source",
        "announcement_url",
    }
    financial_cols = [col for col in modeling.columns if col not in label_metadata]
    for col in financial_cols:
        missing = int(modeling[col].isna().sum())
        rows.append(
            {
                "check_name": "financial_feature_missing_rate",
                "field": col,
                "actual": round(missing / len(modeling), 6) if len(modeling) else "",
                "expected": "",
                "status": "info",
                "details": f"missing_rows={missing}; total_rows={len(modeling)}",
            }
        )
    return pd.DataFrame(rows)


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    model_universe = load_model_universe()
    risk = load_risk_announcements(set(model_universe["stock_code"]))
    labels, evidence = build_labels_and_evidence(model_universe, risk)
    modeling = build_modeling_dataset(labels)

    evidence.to_csv(ST_EVIDENCE_OUTPUT, index=False, encoding="utf-8-sig")
    labels.to_csv(ST_LABEL_OUTPUT, index=False, encoding="utf-8-sig")
    modeling.to_csv(MODELING_OUTPUT, index=False, encoding="utf-8-sig")

    st_quality = build_st_quality(model_universe, labels, evidence, risk)
    modeling_quality = build_modeling_quality(modeling)
    st_quality.to_csv(ST_QUALITY_OUTPUT, index=False, encoding="utf-8-sig")
    modeling_quality.to_csv(MODELING_QUALITY_OUTPUT, index=False, encoding="utf-8-sig")

    print("Full ST labels and base modeling dataset built.")
    print(f"model_universe_companies: {len(model_universe)}")
    print(f"st_label_rows: {len(labels)}")
    print(f"positive_st_labels: {int(labels['is_st'].sum())}")
    print(f"st_evidence_rows: {len(evidence)}")
    print(f"modeling_rows: {len(modeling)}")
    print(f"st_quality_fail_rows: {int((st_quality['status'] == 'fail').sum())}")
    print(f"modeling_quality_fail_rows: {int((modeling_quality['status'] == 'fail').sum())}")


if __name__ == "__main__":
    main()
