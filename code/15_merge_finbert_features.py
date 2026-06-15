"""
Stage 5.4: merge sentiment features with the Stage 4 sparse feature matrix.
"""
import argparse
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULT_DIR = PROJECT_ROOT / "outputs" / "results"
MODEL_DIR = PROJECT_ROOT / "models"

X_INPUT = PROCESSED_DIR / "feature_matrix_X.npz"
FEATURE_NAMES_INPUT = PROCESSED_DIR / "feature_names.csv"
META_INPUT = PROCESSED_DIR / "feature_matrix_metadata.csv"
SENTIMENT_INPUT = PROCESSED_DIR / "finbert_sentiment_features.csv"

X_OUTPUT = PROCESSED_DIR / "feature_matrix_X_with_finbert.npz"
FEATURE_NAMES_OUTPUT = PROCESSED_DIR / "feature_names_with_finbert.csv"
META_OUTPUT = PROCESSED_DIR / "feature_matrix_metadata_with_finbert.csv"
PREPROCESSOR_OUTPUT = MODEL_DIR / "finbert_feature_preprocessor.pkl"
SUMMARY_OUTPUT = RESULT_DIR / "finbert_merge_summary.csv"


KEYS = ["stock_code", "label_year", "feature_year"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentiment-input", default=str(SENTIMENT_INPUT))
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    x = sparse.load_npz(X_INPUT)
    names = pd.read_csv(FEATURE_NAMES_INPUT)
    meta = pd.read_csv(META_INPUT, dtype={"stock_code": str})
    sentiment = pd.read_csv(args.sentiment_input, dtype={"stock_code": str})
    if args.max_samples:
        x = x[: args.max_samples]
        meta = meta.head(args.max_samples).copy()

    for frame in [meta, sentiment]:
        frame["label_year"] = pd.to_numeric(frame["label_year"], errors="coerce").astype(int)
        frame["feature_year"] = pd.to_numeric(frame["feature_year"], errors="coerce").astype(int)

    feature_cols = [col for col in sentiment.columns if col.startswith("finbert_")]
    merged = meta[KEYS + ["stock_name"]].merge(sentiment[KEYS + feature_cols], on=KEYS, how="left", validate="one_to_one")
    raw_finbert = merged[feature_cols].apply(pd.to_numeric, errors="coerce")
    missing_rows = int(raw_finbert.isna().all(axis=1).sum())
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    finbert_scaled = scaler.fit_transform(imputer.fit_transform(raw_finbert))

    out = sparse.hstack([x, sparse.csr_matrix(finbert_scaled)], format="csr")
    sparse.save_npz(X_OUTPUT, out)
    names_out = pd.concat(
        [
            names,
            pd.DataFrame({"feature_name": feature_cols, "feature_group": "finbert_sentiment"}),
        ],
        ignore_index=True,
    )
    names_out.to_csv(FEATURE_NAMES_OUTPUT, index=False, encoding="utf-8-sig")
    meta.to_csv(META_OUTPUT, index=False, encoding="utf-8-sig")
    with PREPROCESSOR_OUTPUT.open("wb") as f:
        pickle.dump({"imputer": imputer, "scaler": scaler, "feature_cols": feature_cols}, f)

    summary = {
        "input_rows": int(x.shape[0]),
        "input_features": int(x.shape[1]),
        "sentiment_rows": int(len(sentiment)),
        "matched_rows": int(len(merged) - missing_rows),
        "missing_sentiment_rows": missing_rows,
        "finbert_features": len(feature_cols),
        "output_rows": int(out.shape[0]),
        "output_features": int(out.shape[1]),
        "output_matrix": str(X_OUTPUT),
    }
    pd.DataFrame([summary]).to_csv(SUMMARY_OUTPUT, index=False, encoding="utf-8-sig")
    joblib.dump({"feature_cols": feature_cols}, MODEL_DIR / "finbert_feature_columns.pkl")
    print(f"Saved merged matrix rows={out.shape[0]} cols={out.shape[1]}")


if __name__ == "__main__":
    main()
