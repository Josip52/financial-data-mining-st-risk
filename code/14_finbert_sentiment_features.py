"""
Stage 5.1-5.3: build FinBERT or fallback financial sentiment features.
"""
import argparse
import importlib.util
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULT_DIR = PROJECT_ROOT / "outputs" / "results"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"

PANEL_INPUT = PROCESSED_DIR / "cleaned_modeling_panel.csv"
X_INPUT = PROCESSED_DIR / "feature_matrix_X.npz"
Y_INPUT = PROCESSED_DIR / "feature_labels_y.csv"
FEATURE_NAMES_INPUT = PROCESSED_DIR / "feature_names.csv"
FEATURE_OUTPUT = PROCESSED_DIR / "finbert_sentiment_features.csv"
SUMMARY_OUTPUT = RESULT_DIR / "finbert_feature_summary.csv"
RUN_LOG_OUTPUT = LOG_DIR / "finbert_sentiment_run_log.csv"
ENV_CHECK_OUTPUT = LOG_DIR / "stage5_finbert_environment_check.csv"

MODEL_NAME = "yiyanghkust/finbert-tone-chinese"

NEGATIVE_WORDS = [
    "亏损", "资不抵债", "偿债压力", "资金紧张", "债务逾期", "违约", "经营困难",
    "持续经营存在重大不确定性", "退市风险", "风险警示", "特别处理", "终止上市",
    "保留意见", "无法表示意见", "否定意见", "非标准审计意见", "立案调查", "行政处罚",
    "诉讼", "仲裁", "违规", "资产减值", "商誉减值", "计提减值", "减值准备",
]
POSITIVE_WORDS = [
    "盈利增长", "扭亏为盈", "经营改善", "现金流改善", "利润增长", "收入增长",
    "稳健经营", "持续盈利", "降本增效", "风险化解", "债务重组完成", "业绩增长",
]
NEUTRAL_HINT_WORDS = ["公司", "报告期", "董事会", "股东", "管理层", "业务", "市场"]


def now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def read_text(path_value: str, max_chars: int) -> tuple[str, str]:
    if not isinstance(path_value, str) or not path_value.strip():
        return "", "missing_path"
    path = Path(path_value)
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            return f.read(max_chars), "ok"
    except FileNotFoundError:
        return "", "not_found"
    except PermissionError:
        return "", "permission_error"
    except OSError:
        return "", "os_error"
    except Exception as exc:
        return "", f"unexpected_error:{type(exc).__name__}"


def split_segments(text: str, max_sentences: int) -> list[str]:
    parts = [p.strip() for p in re.split(r"[。！？；;\n\r]+", text) if p.strip()]
    return parts[:max_sentences]


def count_words(text: str, words: list[str]) -> int:
    return sum(text.count(word) for word in words)


def fallback_segment_probs(segment: str) -> tuple[float, float, float]:
    negative = count_words(segment, NEGATIVE_WORDS)
    positive = count_words(segment, POSITIVE_WORDS)
    neutral = max(count_words(segment, NEUTRAL_HINT_WORDS), 1)
    total = negative + positive + neutral
    return negative / total, neutral / total, positive / total


def summarize_probs(probs: list[tuple[float, float, float]]) -> dict:
    if not probs:
        return {
            "finbert_sentence_count": 0,
            "finbert_negative_mean": 0.0,
            "finbert_neutral_mean": 0.0,
            "finbert_positive_mean": 0.0,
            "finbert_negative_max": 0.0,
            "finbert_positive_max": 0.0,
            "finbert_negative_share_050": 0.0,
            "finbert_positive_share_050": 0.0,
            "finbert_sentiment_score_mean": 0.0,
        }
    arr = np.asarray(probs, dtype=float)
    return {
        "finbert_sentence_count": int(arr.shape[0]),
        "finbert_negative_mean": float(arr[:, 0].mean()),
        "finbert_neutral_mean": float(arr[:, 1].mean()),
        "finbert_positive_mean": float(arr[:, 2].mean()),
        "finbert_negative_max": float(arr[:, 0].max()),
        "finbert_positive_max": float(arr[:, 2].max()),
        "finbert_negative_share_050": float((arr[:, 0] > 0.5).mean()),
        "finbert_positive_share_050": float((arr[:, 2] > 0.5).mean()),
        "finbert_sentiment_score_mean": float((arr[:, 2] - arr[:, 0]).mean()),
    }


def write_environment_check(args, fallback_reason: str | None) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for item, status, detail in [
        ("cleaned_modeling_panel.csv", PANEL_INPUT.exists(), str(PANEL_INPUT)),
        ("feature_matrix_X.npz", X_INPUT.exists(), str(X_INPUT)),
        ("feature_labels_y.csv", Y_INPUT.exists(), str(Y_INPUT)),
        ("feature_names.csv", FEATURE_NAMES_INPUT.exists(), str(FEATURE_NAMES_INPUT)),
        ("transformers_importable", importlib.util.find_spec("transformers") is not None, "required for real FinBERT"),
        ("torch_importable", importlib.util.find_spec("torch") is not None, "required for real FinBERT"),
        ("finbert_model_loaded", fallback_reason is None and not args.fallback_dictionary, MODEL_NAME if fallback_reason is None else fallback_reason),
    ]:
        rows.append({"check_item": item, "status": "pass" if status else "fail", "detail": detail, "checked_at": now_text()})
    pd.DataFrame(rows).to_csv(ENV_CHECK_OUTPUT, index=False, encoding="utf-8-sig")


def can_use_finbert(args) -> tuple[bool, str]:
    if args.fallback_dictionary:
        return False, "fallback_dictionary flag enabled"
    if importlib.util.find_spec("transformers") is None:
        return False, "transformers is not installed"
    if importlib.util.find_spec("torch") is None:
        return False, "torch is not installed"
    return True, ""


def load_finbert(model_name: str):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import torch

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    return tokenizer, model, device, id2label


def infer_finbert_probs(segments: list[str], tokenizer, model, device, id2label, batch_size: int, max_seq_length: int):
    import torch

    output = []
    for start in range(0, len(segments), batch_size):
        batch = segments[start : start + batch_size]
        encoded = tokenizer(batch, truncation=True, padding=True, max_length=max_seq_length, return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            probs = torch.softmax(model(**encoded).logits, dim=-1).detach().cpu().numpy()
        for row in probs:
            mapped = {"negative": 0.0, "neutral": 0.0, "positive": 0.0}
            for i, value in enumerate(row):
                label = id2label.get(i, "")
                if "neg" in label or "负" in label:
                    mapped["negative"] = float(value)
                elif "pos" in label or "正" in label:
                    mapped["positive"] = float(value)
                else:
                    mapped["neutral"] += float(value)
            output.append((mapped["negative"], mapped["neutral"], mapped["positive"]))
    return output


def make_output_path(base: Path, suffix: str | None) -> Path:
    if not suffix:
        return base
    return base.with_name(f"{base.stem}_{suffix}{base.suffix}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-text-chars", type=int, default=8000)
    parser.add_argument("--max-sentences-per-doc", type=int, default=30)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--progress-every", type=int, default=500)
    parser.add_argument("--fallback-dictionary", action="store_true")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--output-suffix", default=None)
    args = parser.parse_args()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    start_time = time.time()
    use_finbert, fallback_reason = can_use_finbert(args)
    tokenizer = model = device = id2label = None
    if use_finbert:
        try:
            tokenizer, model, device, id2label = load_finbert(args.model_name)
        except Exception as exc:
            use_finbert = False
            fallback_reason = f"FinBERT model load failed: {type(exc).__name__}: {exc}"

    write_environment_check(args, fallback_reason if not use_finbert else None)

    panel = pd.read_csv(PANEL_INPUT, dtype={"stock_code": str})
    panel["label_year"] = pd.to_numeric(panel["label_year"], errors="coerce").astype(int)
    panel["feature_year"] = pd.to_numeric(panel["feature_year"], errors="coerce").astype(int)
    panel = panel.sort_values(["label_year", "stock_code"]).reset_index(drop=True)
    if args.max_samples:
        panel = panel.head(args.max_samples).copy()
        if args.output_suffix is None:
            args.output_suffix = "sample"

    rows = []
    logs = []
    read_status_counts: dict[str, int] = {}
    for idx, row in panel.iterrows():
        try:
            text, read_status = read_text(row.get("text_path", ""), args.max_text_chars)
            segments = split_segments(text, args.max_sentences_per_doc) if text else []
            if use_finbert and segments:
                probs = infer_finbert_probs(segments, tokenizer, model, device, id2label, args.batch_size, args.max_seq_length)
            else:
                probs = [fallback_segment_probs(segment) for segment in segments]
        except Exception as exc:
            text = ""
            segments = []
            probs = []
            read_status = f"row_error:{type(exc).__name__}"
        read_status_counts[read_status] = read_status_counts.get(read_status, 0) + 1
        feature_row = {
            "stock_code": row["stock_code"],
            "stock_name": row.get("stock_name", ""),
            "label_year": int(row["label_year"]),
            "feature_year": int(row["feature_year"]),
            "finbert_text_available": int(bool(text and segments)),
        }
        feature_row.update(summarize_probs(probs))
        rows.append(feature_row)
        logs.append(
            {
                "stock_code": row["stock_code"],
                "label_year": int(row["label_year"]),
                "feature_year": int(row["feature_year"]),
                "read_status": read_status,
                "text_chars": len(text),
                "segments_used": len(segments),
                "method": "finbert" if use_finbert else "fallback_dictionary",
            }
        )
        if (idx + 1) == 1 or (idx + 1) % max(1, args.progress_every) == 0 or (idx + 1) == len(panel):
            print(f"[{now_text()}] sentiment_features {idx + 1}/{len(panel)}", flush=True)

    feature_path = make_output_path(FEATURE_OUTPUT, args.output_suffix)
    summary_path = make_output_path(SUMMARY_OUTPUT, args.output_suffix)
    log_path = make_output_path(RUN_LOG_OUTPUT, args.output_suffix)
    pd.DataFrame(rows).to_csv(feature_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(logs).to_csv(log_path, index=False, encoding="utf-8-sig")

    summary = {
        "total_samples": len(panel),
        "text_read_success_samples": read_status_counts.get("ok", 0),
        "model_input_samples": int(sum(row["finbert_sentence_count"] > 0 for row in rows)),
        "empty_text_samples": int(sum(row["finbert_text_available"] == 0 for row in rows)),
        "os_error_samples": read_status_counts.get("os_error", 0),
        "permission_error_samples": read_status_counts.get("permission_error", 0),
        "not_found_samples": read_status_counts.get("not_found", 0),
        "missing_path_samples": read_status_counts.get("missing_path", 0),
        "method": "finbert" if use_finbert else "fallback_dictionary",
        "model_name": args.model_name if use_finbert else "",
        "finbert_model_loaded": bool(use_finbert),
        "fallback_reason": "" if use_finbert else fallback_reason,
        "gpu_used": bool(str(device).startswith("cuda")) if device is not None else False,
        "runtime_seconds": round(time.time() - start_time, 3),
        "max_text_chars": args.max_text_chars,
        "max_sentences_per_doc": args.max_sentences_per_doc,
        "batch_size": args.batch_size,
        "created_at": now_text(),
    }
    pd.DataFrame([summary]).to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"Saved sentiment features rows={len(rows)} method={summary['method']} output={feature_path}")


if __name__ == "__main__":
    main()
