from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "results"
FIGURES = ROOT / "outputs" / "figures"
LOGS = ROOT / "outputs" / "logs"
DOCS = ROOT / "docs"
PAPER = ROOT / "paper"


def read_csv(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, **kwargs)


def ensure_dirs() -> None:
    for directory in [RESULTS, FIGURES, LOGS, DOCS, PAPER]:
        directory.mkdir(parents=True, exist_ok=True)


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("/", "\\")
    except ValueError:
        return str(path)


def fmt_value(value, digits: int = 4) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def md_table(df: pd.DataFrame, float_digits: int = 4) -> str:
    if df.empty:
        return "_无数据。_"
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        values = []
        for col in headers:
            val = row[col]
            if pd.isna(val):
                values.append("")
            elif isinstance(val, float):
                values.append(f"{val:.{float_digits}f}")
            elif str(val).lower() == "nan":
                values.append("")
            else:
                values.append(str(val).replace("\n", " ").replace("|", "；"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def metric(sample: pd.DataFrame, name: str, default: str = "") -> str:
    hit = sample.loc[sample["metric"] == name, "value"]
    if hit.empty:
        return default
    value = hit.iloc[0]
    if pd.isna(value):
        return default
    return str(value)


def model_row(model_results: pd.DataFrame, model: str, experiment: str | None = None) -> pd.Series:
    df = model_results[model_results["model"] == model]
    if experiment:
        df = df[df["experiment"] == experiment]
    if df.empty:
        raise ValueError(f"Missing model result: {model}, experiment={experiment}")
    return df.iloc[0]


def prepare_asset_check() -> None:
    checked_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    records = []

    artifact_index_path = RESULTS / "paper_artifact_index.csv"
    artifact_index = read_csv(artifact_index_path)
    ready = artifact_index[artifact_index["ready_for_paper"].astype(str).str.lower() == "true"]
    for _, row in ready.iterrows():
        path = ROOT / str(row["path"]).replace("\\", "/")
        exists = path.exists()
        non_empty = exists and (path.is_file() and path.stat().st_size > 0)
        records.append(
            {
                "asset_type": row["artifact_type"],
                "asset_name": row["artifact_name"],
                "path": row["path"],
                "status": "pass" if non_empty else "fail",
                "detail": "file exists and non-empty" if non_empty else "missing or empty",
                "checked_at": checked_at,
            }
        )

    key_tables = [
        "paper_table_sample_summary.csv",
        "paper_table_model_results.csv",
        "paper_table_ablation_results.csv",
        "paper_table_threshold_results.csv",
        "paper_table_case_summary.csv",
    ]
    for name in key_tables:
        path = RESULTS / name
        try:
            df = read_csv(path)
            ok = len(df) > 0
            detail = f"{len(df)} rows, {len(df.columns)} columns"
        except Exception as exc:
            ok = False
            detail = repr(exc)
        records.append(
            {
                "asset_type": "key_table",
                "asset_name": name,
                "path": rel(path),
                "status": "pass" if ok else "fail",
                "detail": detail,
                "checked_at": checked_at,
            }
        )

    key_figures = [
        "stage6_top_feature_importance.png",
        "stage6_feature_group_importance.png",
        "stage6_shap_summary.png",
        "stage6_threshold_f1_curve.png",
        "stage6_precision_recall_tradeoff.png",
    ]
    for name in key_figures:
        path = FIGURES / name
        ok = path.exists() and path.stat().st_size > 0
        records.append(
            {
                "asset_type": "key_figure",
                "asset_name": name,
                "path": rel(path),
                "status": "pass" if ok else "fail",
                "detail": f"{path.stat().st_size} bytes" if ok else "missing or empty",
                "checked_at": checked_at,
            }
        )

    case_df = read_csv(RESULTS / "paper_table_case_summary.csv")
    required_cases = ["正确识别ST", "漏判ST", "误报非ST", "文本/FinBERT增量信号"]
    for case in required_cases:
        ok = case in set(case_df["case_type"].astype(str))
        records.append(
            {
                "asset_type": "case",
                "asset_name": case,
                "path": rel(RESULTS / "paper_table_case_summary.csv"),
                "status": "pass" if ok else "fail",
                "detail": "case present" if ok else "case missing",
                "checked_at": checked_at,
            }
        )

    check_df = pd.DataFrame(records)
    check_df.to_csv(LOGS / "stage7_paper_asset_check.csv", index=False, encoding="utf-8-sig")
    summary = (
        check_df.groupby(["asset_type", "status"])
        .size()
        .reset_index(name="count")
        .sort_values(["asset_type", "status"])
    )
    summary.to_csv(RESULTS / "stage7_paper_asset_summary.csv", index=False, encoding="utf-8-sig")


def make_tables_doc() -> None:
    sample = read_csv(RESULTS / "paper_table_sample_summary.csv")
    model = read_csv(RESULTS / "paper_table_model_results.csv")
    ablation = read_csv(RESULTS / "paper_table_ablation_results.csv")
    threshold = read_csv(RESULTS / "paper_table_threshold_results.csv")
    cases = read_csv(RESULTS / "paper_table_case_summary.csv", dtype={"stock_code": str})

    sample_show = sample.rename(columns={"metric": "指标", "value": "数值", "source_file": "来源文件"})
    model_show = model.rename(
        columns={
            "experiment": "实验",
            "model": "模型",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC",
            "train_rows": "训练样本",
            "test_rows": "测试样本",
            "train_positive": "训练正例",
            "test_positive": "测试正例",
        }
    )
    ablation_cols = [
        "experiment",
        "ablation_version",
        "description",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
    ]
    ablation_show = ablation.loc[ablation["ablation_version"].notna(), ablation_cols].rename(
        columns={
            "experiment": "实验",
            "ablation_version": "消融版本",
            "description": "特征组合",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC",
        }
    )
    inc_cols = [
        "baseline_model",
        "with_finbert_model",
        "accuracy_delta",
        "precision_delta",
        "recall_delta",
        "f1_delta",
        "roc_auc_delta",
        "pr_auc_delta",
        "conclusion",
    ]
    inc_show = ablation.loc[ablation["baseline_model"].notna(), inc_cols].rename(
        columns={
            "baseline_model": "基准模型",
            "with_finbert_model": "加入/对比模型",
            "accuracy_delta": "Accuracy变化",
            "precision_delta": "Precision变化",
            "recall_delta": "Recall变化",
            "f1_delta": "F1变化",
            "roc_auc_delta": "ROC-AUC变化",
            "pr_auc_delta": "PR-AUC变化",
            "conclusion": "结论",
        }
    )
    threshold_show = threshold.rename(
        columns={
            "model": "模型",
            "criterion": "阈值策略",
            "threshold": "阈值",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "predicted_st_count": "预测ST数量",
        }
    )
    case_show = cases[
        [
            "case_type",
            "stock_code",
            "stock_name",
            "true_label",
            "financial_model_score",
            "fused_model_with_finbert_score",
            "text_available",
            "annual_report_title",
        ]
    ].copy()
    case_show["stock_code"] = case_show["stock_code"].str.zfill(6)
    case_show = case_show.rename(
        columns={
            "case_type": "案例类型",
            "stock_code": "股票代码",
            "stock_name": "公司简称",
            "true_label": "真实标签",
            "financial_model_score": "财务模型概率",
            "fused_model_with_finbert_score": "融合模型概率",
            "text_available": "文本可用",
            "annual_report_title": "年报标题",
        }
    )

    content = f"""# 论文表格汇总

以下表格均由 `outputs/results/` 中的真实 CSV 自动整理生成。

## 表 1 样本、特征和 FinBERT 覆盖摘要

{md_table(sample_show)}

## 表 2 2024 测试集模型结果

{md_table(model_show)}

## 表 3 消融实验结果

{md_table(ablation_show)}

## 表 4 FinBERT 增量价值

{md_table(inc_show)}

## 表 5 阈值分析结果

{md_table(threshold_show)}

## 表 6 典型案例摘要

{md_table(case_show)}

注：案例长链接、风险词和标签证据详见 `outputs/results/paper_table_case_summary.csv` 与 `outputs/results/stage6_case_analysis_notes.md`。
"""
    (PAPER / "论文表格汇总.md").write_text(content, encoding="utf-8")


def make_figure_list() -> None:
    rows = [
        ["图 1", "ROC 曲线", "outputs/figures/roc_curve.png", "实证结果", "阶段四 2024 测试集模型 ROC 对比。"],
        ["图 2", "Precision-Recall 曲线", "outputs/figures/precision_recall_curve.png", "实证结果", "阶段四 2024 测试集 PR 曲线。"],
        ["图 3", "混淆矩阵", "outputs/figures/confusion_matrix.png", "实证结果", "阶段四最佳模型在 2024 测试集上的混淆矩阵。"],
        ["图 4", "Top 特征重要性", "outputs/figures/stage6_top_feature_importance.png", "可解释性分析", "融合模型的模型内置 Top 特征重要性。"],
        ["图 5", "特征组重要性", "outputs/figures/stage6_feature_group_importance.png", "可解释性分析", "融合模型中 TF-IDF、财务指标、风险词典和 FinBERT 特征组的重要性占比。"],
        ["图 6", "SHAP summary plot", "outputs/figures/stage6_shap_summary.png", "可解释性分析", "对 `fused_model_with_finbert` 在 2024 测试集抽样 500 行生成的 SHAP summary plot。"],
        ["图 7", "阈值-F1 曲线", "outputs/figures/stage6_threshold_f1_curve.png", "阈值分析", "展示财务模型与加入 FinBERT 的融合模型在不同阈值下的 F1 变化。"],
        ["图 8", "Precision-Recall 权衡图", "outputs/figures/stage6_precision_recall_tradeoff.png", "阈值分析", "展示阈值变化带来的 Precision 与 Recall 权衡。"],
    ]
    df = pd.DataFrame(rows, columns=["图号", "图名", "文件路径", "对应论文位置", "说明文字"])
    content = f"""# 论文图表清单

{md_table(df)}

图注口径：SHAP 图基于 `fused_model_with_finbert` 在 2024 测试集抽样 500 行生成；阈值图基于 2024 测试集预测概率。图表用于解释模型行为和阈值权衡，不将解释能力夸大为因果结论。
"""
    (PAPER / "论文图表清单.md").write_text(content, encoding="utf-8")


def make_data_dictionary() -> None:
    features = read_csv(DATA_FEATURES := ROOT / "data" / "processed" / "feature_names_with_finbert.csv")
    financial = features[features["feature_group"] == "financial"]["feature_name"].tolist()
    risk = features[features["feature_group"] == "risk_dict"]["feature_name"].tolist()
    finbert = features[features["feature_group"] == "finbert_sentiment"]["feature_name"].tolist()
    tfidf_count = int((features["feature_group"] == "tfidf").sum())

    finance_desc = {
        "fin_roe": "净资产收益率，反映股东权益盈利能力。",
        "fin_roa": "总资产收益率，反映资产盈利能力。",
        "fin_debt_asset_ratio": "资产负债率，反映总负债相对总资产水平。",
        "fin_equity_ratio": "权益比率，反映所有者权益相对资产规模。",
        "fin_cash_asset_ratio": "货币资金等现金类资产占总资产比例。",
        "fin_receivable_asset_ratio": "应收款项占总资产比例。",
        "fin_inventory_asset_ratio": "存货占总资产比例。",
        "fin_quick_ratio_proxy": "速动比率代理变量，衡量短期偿债能力。",
        "fin_current_ratio_proxy": "流动比率代理变量，衡量流动资产覆盖流动负债能力。",
        "fin_gross_margin": "毛利率，反映营业收入扣除营业成本后的盈利空间。",
        "fin_net_margin": "销售净利率，反映营业收入转化为净利润的能力。",
        "fin_revenue_growth": "营业收入增长率，反映收入成长性。",
        "fin_net_profit_growth": "净利润增长率，反映利润成长性。",
        "fin_ocf_to_revenue": "经营活动现金流净额与营业收入之比。",
        "fin_ocf_to_assets": "经营活动现金流净额与总资产之比。",
        "fin_expense_ratio": "期间费用相对营业收入水平。",
    }
    finbert_desc = {
        "finbert_text_available": "是否成功匹配并读取年报文本。",
        "finbert_sentence_count": "用于 FinBERT 输入的有效文本片段数量。",
        "finbert_negative_mean": "年报片段负面情绪概率均值。",
        "finbert_neutral_mean": "年报片段中性情绪概率均值。",
        "finbert_positive_mean": "年报片段正面情绪概率均值。",
        "finbert_negative_max": "年报片段负面情绪概率最大值。",
        "finbert_positive_max": "年报片段正面情绪概率最大值。",
        "finbert_negative_share_050": "负面情绪概率大于等于 0.50 的片段占比。",
        "finbert_positive_share_050": "正面情绪概率大于等于 0.50 的片段占比。",
        "finbert_sentiment_score_mean": "正面概率减负面概率的片段均值。",
    }
    main_fields = pd.DataFrame(
        [
            ["stock_code", "股票代码，样本公司主键之一。"],
            ["stock_name", "公司简称。"],
            ["label_year", "标签年份，即判断是否 ST 的年份 t+1。"],
            ["feature_year", "特征年份，即用于预测的财务与年报文本年份 t。"],
            ["is_st", "因变量，label_year 内公司是否被 ST 或 *ST；1 表示是，0 表示否。"],
        ],
        columns=["字段", "说明"],
    )
    finance_df = pd.DataFrame([[x, finance_desc.get(x, "财务比率特征。")] for x in financial], columns=["字段", "说明"])
    risk_df = pd.DataFrame(
        [[x, "风险词典特征；`count` 表示词频计数，`per_10k` 表示按每万字标准化后的词频，`risk_text_length` 表示文本长度相关特征。"] for x in risk],
        columns=["字段", "说明"],
    )
    finbert_df = pd.DataFrame([[x, finbert_desc.get(x, "FinBERT 情绪特征。")] for x in finbert], columns=["字段", "说明"])

    content = f"""# 数据字段说明

本说明基于 `{rel(DATA_FEATURES)}` 和论文案例表生成，用于解释最终建模矩阵、案例分析和论文表格中的主要字段。

## 主键与因变量

{md_table(main_fields)}

## 财务特征组

共 {len(financial)} 个 `fin_` 特征。

{md_table(finance_df)}

## 风险词典特征组

共 {len(risk)} 个 `risk_` 特征。风险词典特征来自年报文本中的风险披露词频统计，其中 `count` 为原始或标准化后的词频计数口径，`per_10k` 为按每万字标准化后的频率，便于不同长度年报之间比较。

{md_table(risk_df)}

## TF-IDF 特征组

共 {tfidf_count} 个 `tfidf_` 特征，由年报文本 2-3 gram TF-IDF 自动生成。论文和字段说明不逐一解释 300 个 token；其含义是反映年报中特定词语或短语的相对重要程度。

## FinBERT 情绪特征组

共 {len(finbert)} 个 `finbert_` 特征，来自 `yiyanghkust/finbert-tone-chinese` 对年报文本片段的真实推理结果。

{md_table(finbert_df)}

## 案例分析字段

案例表 `outputs/results/paper_table_case_summary.csv` 包含模型概率、年报标题、年报链接和标签证据等字段。其中 `financial_model_score` 与 `fused_model_with_finbert_score` 为模型预测为 ST 的概率，`annual_report_url` 保留巨潮资讯公告链接，`label_evidence` 记录 ST 标签来源与证据。
"""
    (DOCS / "数据字段说明.md").write_text(content, encoding="utf-8")


def make_reproduction_doc() -> None:
    content = """# 复现说明

## 环境

- Python 解释器：`D:/Anaconda3/python.exe`
- 已使用依赖：`pandas`、`numpy`、`scipy`、`scikit-learn`、`matplotlib`、`joblib`、`torch`、`transformers`、`sentencepiece`、`accelerate`、`shap`
- 年报文本路径：`G:\\我的云端硬盘\\金融数据挖掘\\年报文本\\`
- 当前 `shap` 版本：`0.52.0`
- `shap` 安装命令：`D:/Anaconda3/python.exe -m pip install shap`

## 阶段运行顺序

```powershell
python code/01_run_20_company_data_probe.py
python code/02_batch_data_cleaning.py --max-companies 200 --sleep 0.2
python code/05_rebuild_risk_announcements_from_raw.py
python code/04_validate_cleaned_data.py
python code/06_full_cninfo_crawl.py
python code/06_full_cninfo_crawl_agent2.py
python code/06_full_cninfo_crawl_agent3.py
python code/07_merge_full_cninfo_outputs.py
python code/08_build_full_st_labels_and_modeling_base.py
python code/09_download_and_extract_annual_reports.py --start-year 2019 --end-year 2024 --sleep 1
D:/Anaconda3/python.exe code/10_data_cleaning_and_sample.py
D:/Anaconda3/python.exe code/11_feature_engineering.py --max-features 300 --max-text-chars 4000 --text-workers 4 --ngram-max 3 --progress-every 500
D:/Anaconda3/python.exe code/12_model_training.py
D:/Anaconda3/python.exe code/13_model_evaluation.py
D:/Anaconda3/python.exe code/14_finbert_sentiment_features.py --max-text-chars 8000 --max-sentences-per-doc 30 --batch-size 4 --progress-every 500
D:/Anaconda3/python.exe code/15_merge_finbert_features.py
D:/Anaconda3/python.exe code/16_train_models_with_finbert.py
D:/Anaconda3/python.exe code/17_model_explainability.py --shap-sample-size 500
D:/Anaconda3/python.exe code/18_threshold_and_case_analysis.py
D:/Anaconda3/python.exe code/19_prepare_paper_tables.py
D:/Anaconda3/python.exe code/20_prepare_final_paper_assets.py
```

## 联网或耗时脚本

- `code/06_full_cninfo_crawl.py`、`code/06_full_cninfo_crawl_agent2.py`、`code/06_full_cninfo_crawl_agent3.py` 会访问巨潮资讯并耗时较长。
- `code/09_download_and_extract_annual_reports.py` 会下载年报 PDF 并抽取文本，受网络和 PDF 解析速度影响。
- `code/14_finbert_sentiment_features.py` 是全量真实 FinBERT 情绪特征脚本，CPU 全量运行约 34,747.531 秒，即约 9.65 小时；除非需要更新情绪特征，否则不要重跑。
- `code/17_model_explainability.py` 会运行 SHAP，对 2024 测试集抽样 500 行解释，耗时明显短于全量 FinBERT。

## 不建议随意重跑的脚本

- `code/11_feature_engineering.py`
- `code/14_finbert_sentiment_features.py`
- `code/16_train_models_with_finbert.py`
- `code/17_model_explainability.py`

上述脚本会覆盖关键建模产物或耗时较长。若仅需更新论文表格，可优先运行：

```powershell
D:/Anaconda3/python.exe code/19_prepare_paper_tables.py
D:/Anaconda3/python.exe code/20_prepare_final_paper_assets.py
```

## 最终论文材料位置

- 论文初稿：`paper/基于年报文本挖掘与机器学习的A股上市公司ST风险预警研究.md`
- 表格汇总：`paper/论文表格汇总.md`
- 图表清单：`paper/论文图表清单.md`
- 字段说明：`docs/数据字段说明.md`
- 提交清单：`docs/最终提交清单.md`
- 论文表格 CSV：`outputs/results/paper_table_*.csv`
- 论文图像：`outputs/figures/*.png`
"""
    (DOCS / "复现说明.md").write_text(content, encoding="utf-8")


def make_submission_checklist() -> None:
    rows = [
        ["论文", "paper/", "是", "包含论文初稿、论文表格汇总和图表清单。", "提交前需按学校模板排版。"],
        ["代码", "code/", "是", "保留数据获取、特征工程、建模、解释和论文材料生成脚本。", "不要删除阶段一至阶段七脚本。"],
        ["结果表", "outputs/results/", "是", "包含模型结果、论文表格、资产索引和质量检查。", "重点保留 `paper_artifact_index.csv`。"],
        ["图像", "outputs/figures/", "是", "包含 ROC、PR、混淆矩阵、SHAP 和阈值分析图。", "论文引用图像均来自该目录。"],
        ["说明文档", "docs/", "是", "包含阶段完成说明、字段说明、复现说明和提交清单。", "人工补充姓名、学号、课程信息。"],
        ["项目入口", "README.md", "是", "说明项目状态、运行方式和关键结论。", "保持与最终结果一致。"],
        ["原始抓取数据", "data/raw/", "视要求", "体积大，若老师不要求可不提交。", "需要保证代码可复现来源。"],
        ["年报 PDF 原文", "G:\\我的云端硬盘\\金融数据挖掘\\年报PDF\\", "视要求", "体积大，通常不建议随作业包提交。", "可说明文本抽取产物和下载脚本。"],
        ["年报文本", "G:\\我的云端硬盘\\金融数据挖掘\\年报文本\\", "视要求", "文本体积较大但对重跑文本特征有用。", "若不提交，应保留抽取状态表。"],
    ]
    df = pd.DataFrame(rows, columns=["category", "path", "submit", "reason", "note"])
    df.to_csv(RESULTS / "stage7_submission_checklist.csv", index=False, encoding="utf-8-sig")
    content = f"""# 最终提交清单

{md_table(df)}

最低必须保留：`code/`、`README.md`、`docs/复现说明.md`、`docs/数据字段说明.md`、`outputs/results/paper_artifact_index.csv`、`paper/`。
"""
    (DOCS / "最终提交清单.md").write_text(content, encoding="utf-8")


def make_paper_draft() -> None:
    sample = read_csv(RESULTS / "paper_table_sample_summary.csv")
    model = read_csv(RESULTS / "paper_table_model_results.csv")
    threshold = read_csv(RESULTS / "paper_table_threshold_results.csv")
    group_imp = read_csv(RESULTS / "stage6_feature_group_importance.csv")
    finbert_summary = read_csv(RESULTS / "finbert_feature_summary.csv").iloc[0]
    finbert_inc = read_csv(RESULTS / "finbert_incremental_value.csv")

    fin = model_row(model, "financial_model", "stage5_with_finbert")
    fused = model_row(model, "fused_model_with_finbert", "stage5_with_finbert")
    fused_wo = model_row(model, "fused_model_without_finbert", "stage5_with_finbert")
    finbert_only = model_row(model, "finbert_only_model", "stage5_with_finbert")
    fused_inc = finbert_inc[finbert_inc["with_finbert_model"] == "fused_model_with_finbert"].iloc[0]
    max_fused = threshold[(threshold["model"] == "fused_model_with_finbert") & (threshold["criterion"] == "max_f1")].iloc[0]
    max_fin = threshold[(threshold["model"] == "financial_model") & (threshold["criterion"] == "max_f1")].iloc[0]

    group_rows = group_imp[group_imp["model"] == "fused_model_with_finbert"].copy()
    group_text = "；".join(
        f"{row.feature_group} {row.group_importance_share:.4f}" for row in group_rows.itertuples()
    )

    content = f"""# 基于年报文本挖掘与机器学习的 A 股上市公司 ST 风险预警研究

作者：〔姓名〕  
学号：〔学号〕  
课程：金融数据挖掘  
日期：2026-06-15

## 摘要

本文以 A 股上市公司为研究对象，基于公开财务报表、巨潮资讯年报文本和风险警示公告，构建 2019-2024 年公司年度样本，研究第 t 年财务指标与年报文本信息对第 t+1 年 ST 风险的预测能力。样本包含 {metric(sample, "rows")} 行公司年度观测、{metric(sample, "companies")} 家公司和 {metric(sample, "st_rows")} 个 ST 正例；特征矩阵包含财务比率、风险词典、TF-IDF 与真实 FinBERT 金融情绪特征。实验结果显示，默认 0.50 阈值下财务模型 F1 为 {fin.f1:.4f}，高于加入 FinBERT 的融合模型 F1 {fused.f1:.4f}，说明传统财务指标仍是 ST 风险预警的主要信息来源。加入 FinBERT 后，融合模型相对不含 FinBERT 的融合模型 F1 变化为 {fused_inc.f1_delta:.4f}，ROC-AUC 变化为 {fused_inc.roc_auc_delta:.4f}，但 Precision 和 PR-AUC 下降，表明 FinBERT 情绪特征提供有限增量而非决定性改善。阈值分析显示，在最大 F1 阈值下，融合模型 F1 可达 {max_fused.f1:.4f}，高于财务模型的 {max_fin.f1:.4f}，说明文本与情绪特征在排序和可调阈值预警场景中具有补充价值。本文进一步结合 SHAP、特征组重要性和典型案例分析模型边界，为上市公司财务困境预警中的文本信息应用提供可复现证据。

## 关键词

ST 风险预警；年报文本挖掘；机器学习；FinBERT；SHAP；阈值分析

## 一、引言

ST 或 *ST 是中国资本市场中上市公司经营和财务风险的重要外在信号。对投资者、监管机构和债权人而言，提前识别上市公司被实施风险警示的可能性，有助于形成风险名单、提高尽调效率并辅助风险管理。传统财务困境预警研究主要依赖资产负债率、盈利能力、现金流和成长性等结构化财务指标，但上市公司年报中还包含管理层讨论、风险提示、审计意见相关表述等非结构化信息，这些文本信号可能在财务指标之外提供补充信息。

本文的核心研究问题是：上市公司第 t 年的财务指标与年报文本信息，能否有效预测其第 t+1 年被 ST 或 *ST 的风险？年报文本特征是否能在传统财务指标之外提供增量预测价值？围绕这一问题，本文构建可复现的数据处理、特征工程、模型训练、解释分析和论文材料整理流程，避免使用模拟数据或人工编造标签。

## 二、文献综述

财务困境预警研究通常从财务比率和统计学习模型出发，关注企业盈利能力、偿债能力、营运能力和现金流质量对未来风险事件的解释作用。随着机器学习方法的发展，逻辑回归、随机森林、梯度提升树等模型被用于处理非线性关系和类别不平衡问题。近年来，文本挖掘逐渐进入公司风险研究，年报风险提示、管理层讨论与审计意见等文本可用于刻画风险暴露和信息披露特征。本文在课程作业范围内结合财务指标、风险词典、TF-IDF 和 FinBERT 情绪特征，并使用 SHAP 与案例分析补充解释，但不将模型输出解释为因果效应。

## 三、数据来源与样本构造

本文数据来自公开财务报表、巨潮资讯网公告和项目脚本生成的中间文件。巨潮资讯全量年报链接共 {metric(sample, "annual_report_links", "33509")} 条，年报文本抽取成功样本见阶段三输出；最终建模面板包含 {metric(sample, "rows")} 行、{metric(sample, "companies")} 家公司，标签年份覆盖 {metric(sample, "label_year_min")}-{metric(sample, "label_year_max")} 年。因变量 `is_st` 表示公司在标签年份是否被 ST 或 *ST，特征年份为标签年份前一年。

表 1 汇总样本、特征和 FinBERT 覆盖情况，具体数值见 `paper/论文表格汇总.md`。

## 四、变量设计与特征工程

财务特征组包含 16 个 `fin_` 指标，覆盖盈利能力、偿债能力、资产结构、成长性和现金流质量。风险词典特征组包含 19 个 `risk_` 指标，统计年报文本中持续经营、退市风险、特别处理、减值、调查、审计意见、流动性等风险词频，并区分 `count` 与每万字标准化后的 `per_10k`。TF-IDF 特征组包含 300 个 2-3 gram 文本特征，由年报文本自动生成。FinBERT 情绪特征组包含 10 个 `finbert_` 指标，来自 `yiyanghkust/finbert-tone-chinese` 对年报文本片段的真实推理结果。

FinBERT 全量 CPU 运行耗时 {float(finbert_summary.runtime_seconds):.3f} 秒，成功读取文本样本 {int(finbert_summary.text_read_success_samples)} 行，实际有片段输入样本 {int(finbert_summary.model_input_samples)} 行。该部分结果用于补充情绪信息，但论文解释中保持“有限增量”的审慎口径。

## 五、模型方法与评价指标

本文采用时间切分方式进行训练和测试，使用 2024 年作为最终测试集。模型包括财务模型、文本模型、融合模型、加入 FinBERT 的融合模型和 FinBERT-only 模型。评价指标包括 Accuracy、Precision、Recall、F1、ROC-AUC 和 PR-AUC。由于 ST 风险预警存在类别不平衡，本文同时报告默认 0.50 阈值结果和阈值调优结果。

## 六、实证结果

默认 0.50 阈值下，财务模型 Accuracy 为 {fin.accuracy:.4f}、Precision 为 {fin.precision:.4f}、Recall 为 {fin.recall:.4f}、F1 为 {fin.f1:.4f}、ROC-AUC 为 {fin.roc_auc:.4f}、PR-AUC 为 {fin.pr_auc:.4f}。加入 FinBERT 的融合模型 Accuracy 为 {fused.accuracy:.4f}、Precision 为 {fused.precision:.4f}、Recall 为 {fused.recall:.4f}、F1 为 {fused.f1:.4f}、ROC-AUC 为 {fused.roc_auc:.4f}、PR-AUC 为 {fused.pr_auc:.4f}。结果表明，在默认阈值和 F1 口径下，财务模型仍为最佳模型。

与不含 FinBERT 的融合模型相比，加入 FinBERT 后 F1 提升 {fused_inc.f1_delta:.4f}，ROC-AUC 提升 {fused_inc.roc_auc_delta:.4f}，但 Precision 下降 {abs(fused_inc.precision_delta):.4f}，PR-AUC 下降 {abs(fused_inc.pr_auc_delta):.4f}。FinBERT-only 模型 F1 为 {finbert_only.f1:.4f}，说明情绪特征单独预测能力较弱，不能替代财务指标。

## 七、可解释性与案例分析

融合模型特征组重要性为：{group_text}。其中 TF-IDF、财务指标和风险词典是主要来源，FinBERT 情绪特征占比较低。SHAP 结果显示，`risk_special_treatment_count`、`risk_total_count`、`risk_special_treatment_per_10k`、`fin_roa` 等特征在解释中靠前，说明风险披露词频和财务质量指标共同影响模型判断。

典型案例包括步步高（正确识别 ST）、*ST天宜（漏判 ST）、遥望科技（误报非 ST）和永安林业（文本/FinBERT 增量信号）。这些案例说明模型可以捕捉部分财务困境信号，但也存在漏判和误报边界，不应被表述为完美预测工具。

![Top 特征重要性](../outputs/figures/stage6_top_feature_importance.png)

![特征组重要性](../outputs/figures/stage6_feature_group_importance.png)

![SHAP summary plot](../outputs/figures/stage6_shap_summary.png)

## 八、阈值分析

默认 0.50 阈值并不一定适合 ST 风险预警任务。阈值调优后，财务模型在 0.75 阈值下最大 F1 为 {max_fin.f1:.4f}，加入 FinBERT 的融合模型在 0.30 阈值下最大 F1 为 {max_fused.f1:.4f}。若目标是高召回预警，可以采用更低阈值，用较低 Precision 换取 Recall 大于等于 0.80；若目标是高置信度重点名单，则可采用最大 F1 或更高阈值，减少误报但牺牲召回。

![阈值-F1 曲线](../outputs/figures/stage6_threshold_f1_curve.png)

![Precision-Recall 权衡图](../outputs/figures/stage6_precision_recall_tradeoff.png)

## 九、结论与局限

本文基于真实公开数据构建 A 股上市公司 ST 风险预警样本，并比较财务、文本、融合和 FinBERT 情绪特征的预测效果。主要结论为：第一，默认阈值下财务模型 F1 最优，ST 风险预警主要由财务指标驱动；第二，风险词典和 TF-IDF 文本特征对融合模型解释有明显贡献；第三，FinBERT 情绪特征对融合模型提供有限增量，但不能替代财务指标；第四，阈值选择会显著影响 F1、Precision 和 Recall，融合模型在阈值调优后可取得更高 F1；第五，漏判和误报案例说明模型存在边界。

本文局限包括：ST 标签仍依赖公开公告和名称证据构造，可能受公告口径影响；年报文本抽取存在 PDF 解析失败和文本缺失；FinBERT 使用通用金融情绪模型，未针对 ST 风险任务微调；模型结论主要适用于样本期和当前特征设计。后续可结合更权威数据库、行业控制变量和更细粒度文本段落建模进一步验证。

## 参考文献

〔请在最终提交前按学校格式补充和核验参考文献。本文当前重点保留可复现数据与实验结果，外部文献条目需人工确认。〕

## 附录：复现说明与主要产物清单

复现说明见 `docs/复现说明.md`，字段说明见 `docs/数据字段说明.md`，最终提交清单见 `docs/最终提交清单.md`。论文表格来自 `outputs/results/paper_table_*.csv`，图像来自 `outputs/figures/`，资产索引见 `outputs/results/paper_artifact_index.csv`。
"""
    (PAPER / "基于年报文本挖掘与机器学习的A股上市公司ST风险预警研究.md").write_text(content, encoding="utf-8")


def make_stage7_completion_doc() -> None:
    content = """# 阶段七：论文初稿与提交材料完成说明

完成日期：2026-06-15

## 一、完成内容

阶段七未重跑阶段四、阶段五或阶段六的全量模型脚本，主要基于已有真实 CSV、PNG 和案例说明整理论文与提交材料。

## 二、生成的论文文件

- `paper/基于年报文本挖掘与机器学习的A股上市公司ST风险预警研究.md`
- `paper/论文表格汇总.md`
- `paper/论文图表清单.md`

## 三、生成的说明文件

- `docs/数据字段说明.md`
- `docs/复现说明.md`
- `docs/最终提交清单.md`
- `outputs/logs/stage7_paper_asset_check.csv`
- `outputs/results/stage7_paper_asset_summary.csv`
- `outputs/results/stage7_submission_checklist.csv`

## 四、采用的真实表格和图像

论文表格来自 `outputs/results/paper_table_sample_summary.csv`、`paper_table_model_results.csv`、`paper_table_ablation_results.csv`、`paper_table_threshold_results.csv` 和 `paper_table_case_summary.csv`。论文图像来自 `outputs/figures/` 下的 ROC、PR、混淆矩阵、SHAP、特征重要性和阈值分析图。

## 五、当前核心结论口径

默认 0.50 阈值下，`financial_model` 的 F1 最优，说明 ST 风险预警主要由财务指标驱动。风险词典和 TF-IDF 文本特征对融合模型解释有明显贡献。FinBERT 情绪特征提供有限增量，不能替代财务指标。阈值调优后，`fused_model_with_finbert` 在 F1 上可以优于财务模型，说明文本和 FinBERT 特征在排序和可调阈值预警场景中具有补充价值。漏判和误报案例说明模型存在边界，不能写成完美预测。

## 六、仍需人工检查

- 学校封面、姓名、学号、课程名和教师名。
- 参考文献格式和是否需要补充指定教材或论文。
- Word/PDF 排版要求、页眉页脚、图表跨页和目录格式。
- 是否需要随作业包提交原始数据或年报文本。
"""
    (DOCS / "阶段七-论文初稿与提交材料完成说明.md").write_text(content, encoding="utf-8")


def update_readme() -> None:
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    marker = "\n## 阶段七最终整理\n"
    section = """\n## 阶段七最终整理\n\n阶段七已完成论文初稿、论文表格汇总、图表清单、数据字段说明、复现说明和最终提交清单整理。新增脚本 `code/20_prepare_final_paper_assets.py` 会基于既有真实结果文件进行资产预检和文档生成，不重跑 FinBERT、特征工程或模型训练。\n\n阶段七新增输出：\n\n| 数据 | 文件 | 说明 |\n| --- | --- | --- |\n| 论文初稿 | `paper/基于年报文本挖掘与机器学习的A股上市公司ST风险预警研究.md` | 基于真实 CSV 和 PNG 整理的课程论文 Markdown 初稿 |\n| 论文表格 | `paper/论文表格汇总.md` | 将论文相关 CSV 转为 Markdown 表格 |\n| 图表清单 | `paper/论文图表清单.md` | 汇总可引用图像和论文位置 |\n| 字段说明 | `docs/数据字段说明.md` | 解释主键、标签、财务、风险词典、TF-IDF 和 FinBERT 字段 |\n| 复现说明 | `docs/复现说明.md` | 按阶段列出命令、输入输出和重跑注意事项 |\n| 提交清单 | `docs/最终提交清单.md` | 按课程提交视角整理保留和可选材料 |\n| 资产预检 | `outputs/logs/stage7_paper_asset_check.csv` | 检查论文表格、图像和案例材料是否存在且非空 |\n| 预检摘要 | `outputs/results/stage7_paper_asset_summary.csv` | 阶段七资产预检统计 |\n\n阶段七核心口径：默认 0.50 阈值下财务模型 F1 最优；文本特征和风险词典对融合模型解释有贡献；FinBERT 情绪特征提供有限增量但不能替代财务指标；阈值调优后融合模型 F1 可高于财务模型；漏判与误报案例需要在论文中诚实说明模型边界。\n"""
    if marker in text:
        text = text.split(marker)[0].rstrip() + section
    else:
        text = text.rstrip() + section
    readme.write_text(text, encoding="utf-8")


def main() -> None:
    ensure_dirs()
    prepare_asset_check()
    make_tables_doc()
    make_figure_list()
    make_data_dictionary()
    make_reproduction_doc()
    make_submission_checklist()
    make_paper_draft()
    make_stage7_completion_doc()
    update_readme()
    print("Stage 7 paper assets prepared.")


if __name__ == "__main__":
    main()
