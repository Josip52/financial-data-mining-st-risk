# China A-Share Corporate Distress (ST/*ST) Early-Warning Pipeline

An end-to-end, fully reproducible machine learning and NLP pipeline predicting next-year Special Treatment (`ST` / `*ST`) corporate distress risk across Chinese A-share listed companies using structured financial statements, annual report text mining, and PyTorch/FinBERT sentiment inference.

> **Reproducibility & Data Integrity:** Zero synthetic data, zero fabricated labels, and strict temporal splitting (`feature_year = label_year - 1`) to prevent look-ahead bias. All reported metrics, tables, and visualisations are generated directly from versioned pipeline scripts.

---

## Key Highlights

- **Scale & Data Engineering:** 32,628 firm-year observations covering **5,438 A-share listed companies (2019–2024)** with **849 verified ST/*ST events**; automated CNINFO announcement scraping (33,509 annual report links, 1,638 risk-warning notices) and **26,078 annual report PDFs** parsed via PyMuPDF.
- **Multi-Modal Feature Matrix (`32,628 × 345`):**
  - **16 Financial Ratios** (`AKShare`): profitability, solvency, liquidity, growth, and cash-flow quality.
  - **19 Risk-Disclosure Dictionary Features:** raw counts and length-normalised densities (`per_10k` characters) covering going-concern, delisting, litigation, audit-opinion, and liquidity risks.
  - **300 TF-IDF Features:** 2–3 gram annual report representations.
  - **10 FinBERT Sentiment Features:** chunked `PyTorch` + Hugging Face `transformers` (`yiyanghkust/finbert-tone-chinese`) inference across **21,117 firm-year annual reports** (benchmarked at 34,747.5 s / ~9.65 hrs on CPU).
- **Strict Out-of-Time Evaluation:** Train (`2019–2022`: 21,752 rows, 1.73% positive) → Validation (`2023`) → Final Test (`2024`: 5,438 rows, 6.29% positive) using cost-sensitive classifiers (`LogisticRegression(class_weight="balanced")` and `RandomForestClassifier(class_weight="balanced_subsample")`).
- **Explainability & Model Governance:** Feature-group attribution, 500-sample **SHAP** diagnostics, post-hoc decision-threshold optimisation, and false-positive / false-negative case audits.

---

## Pipeline Architecture

```text
AKShare Financials + CNINFO Announcements (33,509 links) + PyMuPDF Parsing (26,078 PDFs)
        │
        ▼  [code/01–10] Data Cleaning, Label Verification & Leakage-Free Alignment (t → t+1)
32,628 Firm-Year Panel (5,438 A-Share Firms, 2019–2024; 849 ST Events)
        │
        ▼  [code/11, 14–15] Multi-Modal Feature Engineering (345 Features)
  ├── 16 Financial Ratios
  ├── 19 Risk-Dictionary Features (count & per_10k)
  ├── 300 Annual Report TF-IDF (2–3 grams)
  └── 10 PyTorch / FinBERT Sentiment Features (21,117 texts)
        │
        ▼  [code/12–13, 16] Chronological Split & Cost-Sensitive Training
  ├── Financial-Only Baseline   vs.   Text-Only Model
  └── Fused Model (No FinBERT)  vs.   Fused Model (+ FinBERT)
        │
        ▼  [code/17–18] SHAP Explainability, Threshold Optimisation & Case Diagnostics
outputs/results/*.csv  |  outputs/figures/*.png  |  outputs/logs/*_quality_checks.csv
```

---

## Out-of-Time Results (2024 Test Set, N = 5,438)

### 1. Ranking & Default Threshold (0.50) Comparison

| Model | Feature Set | Accuracy | Precision | Recall | F1 (@0.50) | ROC-AUC | PR-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `financial_model` | 16 Financial Ratios | 0.7872 | 0.1789 | 0.6637 | 0.2818 | 0.7973 | 0.2994 |
| `text_model_without_finbert` | Risk Dict + TF-IDF | 0.7529 | 0.1233 | 0.4795 | 0.1962 | 0.6693 | 0.1674 |
| `fused_model_without_finbert` | Financial + Risk Dict + TF-IDF | 0.9421 | 0.7015 | 0.1374 | 0.2298 | 0.8169 | **0.3778** |
| `finbert_only_model` | 10 FinBERT Sentiment Features | 0.2471 | 0.0667 | 0.8450 | 0.1237 | 0.5158 | 0.0698 |
| `fused_model_with_finbert` | Financial + Risk Dict + TF-IDF + FinBERT | 0.9412 | 0.6375 | 0.1491 | 0.2417 | **0.8261** | 0.3746 |

### 2. Post-Hoc Decision Threshold Optimisation

Because tree-ensemble probabilities under severe class imbalance (1.73% training positives) are conservative relative to a fixed `0.50` cutoff, post-hoc threshold optimisation separates ranking quality from operating-point calibration:

| Model | Operating Policy | Threshold | Precision | Recall | F1 | Flagged Firms |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `financial_model` | Max F1 | 0.75 | 0.3326 | 0.4327 | 0.3761 | 445 |
| `fused_model_with_finbert` | **Max F1** | **0.30** | **0.4188** | 0.3772 | **0.3969** | **308** |
| `financial_model` | High-Recall Watchlist (Recall >= 0.80) | 0.35 | 0.1295 | 0.8012 | 0.2229 | 2,116 |
| `fused_model_with_finbert` | High-Recall Watchlist (Recall >= 0.80) | 0.05 | 0.1277 | **0.8333** | 0.2214 | 2,232 |

### 3. Empirical Takeaways & Ablation Findings

- **Structured + Annual Report Text Delivers Clear Uplift:** Adding domain risk-dictionary and TF-IDF features to financial ratios improved out-of-time **ROC-AUC from 0.7973 to 0.8261 (+2.88 pts)**, lifted **PR-AUC by +25% (0.2994 → 0.3746)**, and raised optimal **F1 from 0.3761 to 0.3969** while cutting false-positive watchlist size from 445 to 308 firms.
- **Prudent FinBERT Ablation Result:** Adding off-the-shelf `yiyanghkust/finbert-tone-chinese` on top of `fused_model_without_finbert` yielded modest gains in ROC-AUC (`+0.0092`) and F1 (`+0.0119`) but slight dips in Precision (`-0.0640`) and PR-AUC (`-0.0032`), accounting for only **1.80%** of feature-group importance (vs. TF-IDF 48.20%, Financial Ratios 31.31%, Risk Dictionary 18.69%). Because A-share annual reports contain heavy compliance boilerplate and ST triggers follow strict accounting rules, generic sentiment models act as a marginal supplement rather than a replacement for hard financial indicators.

### Visual Diagnostics

| Threshold–F1 Tradeoff (2024 Test Set) | SHAP Feature Attribution (500-Sample Audit) |
| :---: | :---: |
| ![Threshold F1 Curve](outputs/figures/stage6_threshold_f1_curve.png) | ![SHAP Summary](outputs/figures/stage6_shap_summary.png) |

---

## Repository Structure

```text
.
├── code/                      # End-to-end staged pipeline scripts (01–18) & config.py
│   ├── 06–09_*.py             # CNINFO scraping, label construction & PyMuPDF extraction
│   ├── 10–13_*.py             # Cleaning, feature engineering, baseline training & eval
│   ├── 14–16_*.py             # PyTorch/FinBERT chunked inference & fused model training
│   └── 17–18_*.py             # SHAP explainability, threshold analysis & case studies
├── data/processed/            # Verified intermediate tables, ST evidence & quality logs
├── outputs/
│   ├── figures/               # ROC, PR, confusion matrix, threshold & SHAP plots
│   ├── results/               # Model metrics, ablation tables & quality-check CSVs
│   └── logs/                  # Pipeline execution logs & FinBERT runtime profiles
├── docs/                      # Detailed Chinese reproduction guide & data dictionary
├── paper/                     # Full empirical research paper (Markdown / DOCX)
└── requirements.txt           # Pinned core Python dependencies
```

---

## Quick Start & Reproducibility

### 1. Environment Setup

```bash
pip install -r requirements.txt
```

Core dependencies: `python >= 3.10`, `torch`, `transformers`, `accelerate`, `scikit-learn`, `pandas`, `numpy`, `scipy`, `shap`, `akshare`, `pymupdf`, `matplotlib`.

### 2. Running the Pipeline

To keep repository size manageable, raw scraped financials and full annual report PDF archives (~26k texts) are omitted; all processed metadata, quality checks, and evaluation artefacts are included.

```bash
# Stage 4: Feature engineering & baseline models (Financial / Text / Fused)
python code/11_feature_engineering.py
python code/12_model_training.py
python code/13_model_evaluation.py

# Stage 5 (Optional, ~9.65h on CPU): PyTorch/FinBERT sentiment extraction & fused training
python code/14_finbert_sentiment_features.py
python code/15_merge_finbert_features.py
python code/16_train_models_with_finbert.py

# Stage 6: SHAP explainability, threshold optimisation & case studies
python code/17_model_explainability.py
python code/18_threshold_and_case_analysis.py
```

For full stage-by-stage reproduction instructions (including raw CNINFO crawling and data dictionary), see [`docs/复现说明.md`](docs/复现说明.md) and [`docs/数据字段说明.md`](docs/数据字段说明.md).
