# 金融数据挖掘期末作业

## GitHub 托管版本

本项目代码、论文材料、主要实验结果表、图像、复现说明和关键处理后数据已托管至 GitHub：

```text
https://github.com/Josip52/financial-data-mining-st-risk
```

当前论文复现实验对应提交版本：`46e3f4d`。

为控制仓库体积，GitHub 仓库主要保留可复现实验所需材料；原始财务抓取数据、巨潮资讯年报 PDF 原文及年报全文文本体积较大，未作为完整原始数据包上传，可根据 `docs/复现说明.md` 中的脚本流程重新获取或生成。

## 当前阶段

项目已完成阶段一至阶段八的全部主线工作，并已生成正式版课程论文。当前仓库包含数据抓取、ST 标签构造、年报文本抽取、特征工程、模型训练、FinBERT 情绪特征、可解释性与阈值分析、论文材料整理、复现说明和终稿质量检查材料。

已完成内容：

1. 6 月 8 日-6 月 10 日：固化研究方案，并跑通 20 家公司数据获取流程。
2. 6 月 11 日-6 月 14 日：批量获取并清洗股票池、财务报表、年报链接和小样本/阶段性 ST 标签。
3. 6 月 10 日补充：完成全 A 股模型股票池的巨潮资讯全量抓取、分片合并、清洗去重和质量检查。
4. 阶段二收尾：基于全量风险警示公告、当前简称和可用历史名称记录，构造 2019-2024 年全量年度 ST 标签，并用 `label_year - 1` 财务报表生成基础建模数据集。
5. 阶段三（6 月 11 日-6 月 12 日）：基于全量年报链接下载 PDF，完成 PDF 转文本，生成状态表、失败日志和质量检查报告。
6. 阶段四（6 月 12 日-6 月 13 日）：构造 32,628 行公司-年份建模面板，生成财务比率、风险词典和 TF-IDF 特征，完成财务模型、文本模型和融合模型训练，并输出最终评估图表。
7. 阶段五（6 月 14 日-6 月 15 日）：完成 `transformers`、`torch` 和 `yiyanghkust/finbert-tone-chinese` 环境配置，基于真实 FinBERT 对年报文本构造 10 个金融情绪特征，完成与阶段四特征矩阵的合并和模型对比。
8. 阶段六（6 月 15 日）：完成融合模型特征组重要性、SHAP 解释、阈值分析和典型案例分析，并整理论文可用表格与图像索引。
9. 阶段七（6 月 15 日）：完成论文初稿、论文表格汇总、图表清单、字段说明、复现说明、最终提交清单和论文资产预检。
10. 阶段八（6 月 15 日）：完成论文终稿润色、结构补强和质量检查，生成正式版 Word/PDF 成果。

最终提交入口：

| 类型 | 文件 | 说明 |
| --- | --- | --- |
| 正式版 PDF | `基于年报文本挖掘与机器学习的A股上市公司ST风险预警研究_正式版.pdf` | 按课程论文模板导出的最终 PDF |
| 正式版 Word | `paper/基于年报文本挖掘与机器学习的A股上市公司ST风险预警研究_正式版.docx` | 可继续修改排版的 Word 文档 |
| 论文 Markdown | `paper/基于年报文本挖掘与机器学习的A股上市公司ST风险预警研究.md` | 论文正文源稿 |
| 复现说明 | `docs/复现说明.md` | 分阶段命令、输入输出和重跑注意事项 |
| 最终提交清单 | `docs/最终提交清单.md` | 课程提交视角的文件保留建议 |

当前最终可用的巨潮全量结果为：

| 数据 | 文件 | 结果 |
| --- | --- | --- |
| 合并状态表 | `data/processed/full_cninfo_crawl_status_merged.csv` | 5438 家公司，10876 行，failed=0，missing=0 |
| 年报链接 | `data/processed/full_annual_report_links_clean_merged.csv` | 33509 条，覆盖 5287 家公司 |
| 风险警示公告 | `data/processed/full_risk_warning_announcements_merged.csv` | 1638 条，覆盖 312 家公司 |
| 巨潮代码映射 | `data/processed/full_cninfo_stock_code_mapping.csv` | 记录 247 家北交所/历史代码口径差异 |
| 质量检查 | `outputs/results/full_cninfo_merged_quality_checks.csv` | 全部关键检查通过 |

阶段二收尾新增结果为：

| 数据 | 文件 | 结果 |
| --- | --- | --- |
| 全量 ST 标签证据表 | `data/processed/st_label_evidence_full.csv` | 3101 条证据记录 |
| 全量年度 ST 标签表 | `data/processed/st_label_yearly_full.csv` | 32628 行，覆盖 5438 家公司 × 2019-2024 年 |
| 基础建模数据集 | `data/processed/modeling_dataset_base.csv` | 32628 行，以 `stock_code + label_year` 为主键 |
| ST 标签质量检查 | `outputs/results/st_label_full_quality_checks.csv` | 关键检查失败数 0 |
| 建模数据集质量检查 | `outputs/results/modeling_dataset_base_quality_checks.csv` | 关键检查失败数 0 |

注意：`data/processed/full_cninfo_crawl_status.csv` 只是主线分片结果，只覆盖前 2076 家公司；判断全量覆盖时必须使用 `full_cninfo_crawl_status_merged.csv`。

阶段四最终模型结果见 `outputs/results/final_model_metrics.csv`、`outputs/results/model_comparison.csv` 和 `outputs/figures/`。

阶段五情绪特征增量结果见 `outputs/results/model_comparison_with_finbert.csv`、`outputs/results/finbert_incremental_value.csv` 和 `docs/阶段五-FinBERT情绪特征完成说明.md`。

阶段六至阶段八的可解释性、阈值分析、案例分析和论文整理结果见 `outputs/results/stage6_*`、`outputs/figures/stage6_*`、`paper/` 和 `docs/`。

## 阶段三最终结果

| 指标 | 数值 |
| --- | --- |
| 年报链接总数 | 33,509 |
| PDF 下载成功 | 26,769 |
| PDF 下载失败 | 173 |
| 文本抽取成功 | 26,078 |
| 文本覆盖率 | 97.4% |
| 文本存储位置 | `G:\我的云端硬盘\金融数据挖掘\年报文本\` |

阶段三新增输出：

| 数据 | 文件 | 结果 |
| --- | --- | --- |
| PDF 下载状态表 | `data/processed/annual_report_pdf_download_status.csv` | 26,942 行 |
| 文本抽取状态表 | `data/processed/annual_report_text_extract_status.csv` | 26,078 行 extracted |
| 下载失败日志 | `outputs/logs/annual_report_pdf_download_errors.csv` | 174 条 |
| 文本抽取失败日志 | `outputs/logs/annual_report_text_extract_errors.csv` | — |
| 阶段三质量检查 | `outputs/results/annual_report_pdf_text_quality_checks.csv` | — |
| 阶段三说明 | `docs/阶段三-年报PDF下载与文本抽取完成说明.md` | — |

注意：C 盘 `C:\Users\jiang\OneDrive\金融数据挖掘\` 已在阶段三结束后清理，PDF 原文部分在 Google Drive 备份，文本全部在 Google Drive。后续特征工程读取 `--text-dir` 指向 Google Drive 即可。

## 阶段四最终结果

| 项目 | 数值 |
| --- | --- |
| 清洗后建模面板 | 32,628 行，5,438 家公司，2019-2024 年 |
| ST 正例样本 | 849 行 |
| 匹配年报文本 | 21,133 行 |
| 未匹配年报文本 | 11,495 行，保留样本并在文本特征中自然为空 |
| 特征矩阵 | 32,628 行 × 335 列 |
| 特征组成 | 财务比率 16、风险词典 19、TF-IDF 300 |
| 最佳模型 | `financial_model` |
| 2024 测试集 | 5,438 行，ST 正例 342 行 |
| 最终 Accuracy | 0.7872 |
| 最终 Precision | 0.1789 |
| 最终 Recall | 0.6637 |
| 最终 F1 | 0.2818 |
| 最终 ROC-AUC | 0.7973 |
| 最终 PR-AUC | 0.2994 |

阶段四新增输出：

| 数据 | 文件 | 结果 |
| --- | --- | --- |
| 清洗建模面板 | `data/processed/cleaned_modeling_panel.csv` | 32,628 行 |
| 样本构造日志 | `outputs/logs/sample_filter_log.csv` | 记录过滤、文本匹配数量 |
| 样本构造摘要 | `outputs/results/sample_construction_summary.csv` | rows、companies、ST 正例、文本匹配数 |
| 稀疏特征矩阵 | `data/processed/feature_matrix_X.npz` | 32,628 × 335 |
| 稠密特征矩阵 | `data/processed/feature_matrix_X.csv` | 约 151 MB |
| 标签文件 | `data/processed/feature_labels_y.csv` | 32,628 行 |
| 特征名称 | `data/processed/feature_names.csv` | 335 个特征 |
| 特征工程摘要 | `outputs/results/feature_engineering_summary.csv` | 财务、风险词典、TF-IDF 维度与缺失率 |
| 模型比较 | `outputs/results/model_comparison.csv` | 财务、文本、融合模型测试集指标 |
| 最佳模型 | `models/best_model.pkl` | `financial_model` |
| 最终评估 | `outputs/results/final_model_metrics.csv` | 按年份和最终测试集指标 |
| 消融实验 | `outputs/results/ablation_study.csv` | 财务、文本、融合模型对比 |
| 混淆矩阵 | `outputs/results/confusion_matrix.csv` | 2024 测试集 TN=4054、FP=1042、FN=115、TP=227 |
| 评估图表 | `outputs/figures/` | ROC、PR、混淆矩阵 PNG |

模型结果解释：`financial_model` 在 F1 排序下最佳，表现为召回率较高、精确率较低，适合 ST 风险预警场景。融合模型 ROC-AUC 和 PR-AUC 更高，但默认阈值下召回率较低，因此未成为 F1 口径下的最佳模型。

## 阶段五最终结果

阶段五安装并验证 `transformers`、`torch` 和 `yiyanghkust/finbert-tone-chinese` 后，对全量建模面板运行真实 FinBERT 金融情绪分类。CPU 全量运行耗时约 9.65 小时，未使用 GPU。

| 项目 | 数值 |
| --- | --- |
| 情绪特征方法 | `finbert` |
| FinBERT 模型 | `yiyanghkust/finbert-tone-chinese` |
| FinBERT 模型是否加载 | True |
| 情绪特征覆盖样本 | 32,628 行 |
| 成功读取文本样本 | 21,133 行 |
| 实际有片段输入样本 | 21,117 行 |
| 空文本/无有效片段样本 | 11,511 行 |
| 新增情绪特征 | 10 个 |
| 合并后特征矩阵 | 32,628 行 × 345 列 |
| 加入情绪特征后最佳模型 | `financial_model` |

阶段五主要模型结果：

| 模型 | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| financial_model | 0.7872 | 0.1789 | 0.6637 | 0.2818 | 0.7973 | 0.2994 |
| fused_model_with_finbert | 0.9412 | 0.6375 | 0.1491 | 0.2417 | 0.8261 | 0.3746 |
| fused_model_without_finbert | 0.9421 | 0.7015 | 0.1374 | 0.2298 | 0.8169 | 0.3778 |
| text_model_without_finbert | 0.7529 | 0.1233 | 0.4795 | 0.1962 | 0.6693 | 0.1674 |
| finbert_only_model | 0.2471 | 0.0667 | 0.8450 | 0.1237 | 0.5158 | 0.0698 |

与不含情绪特征的融合模型相比，加入真实 FinBERT 情绪特征后 F1 提升 0.0119、ROC-AUC 提升 0.0092，但 Accuracy 下降 0.0009、Precision 下降 0.0640、PR-AUC 下降 0.0032。整体看，真实 FinBERT 特征提升了融合模型的召回与排序能力，但没有提升 PR-AUC；按 F1 排序，最终最佳模型仍为财务特征模型。


## 运行方式

基础批量清洗流程：

```powershell
python code/01_run_20_company_data_probe.py
python code/02_batch_data_cleaning.py --max-companies 200 --sleep 0.2
python code/05_rebuild_risk_announcements_from_raw.py
python code/04_validate_cleaned_data.py
```

全 A 股巨潮抓取分片：

```powershell
python code/06_full_cninfo_crawl.py
python code/06_full_cninfo_crawl_agent2.py
python code/06_full_cninfo_crawl_agent3.py
```

全量巨潮结果合并与质量检查：

```powershell
python code/07_merge_full_cninfo_outputs.py
```

全量 ST 标签与基础建模数据集：

```powershell
python code/08_build_full_st_labels_and_modeling_base.py
```

年报 PDF 下载与文本抽取：

```powershell
# 分段下载（推荐分年执行）
python code/09_download_and_extract_annual_reports.py --start-year 2019 --end-year 2024 --sleep 1

# 仅文本抽取（已有 PDF 时）
python code/09_download_and_extract_annual_reports.py --extract-only --sleep 0

# 重试失败项
python code/09_download_and_extract_annual_reports.py --retry-failed --sleep 1

# 质量检查
python code/09_download_and_extract_annual_reports.py --quality-only

# 修复状态表（断电/中断后）
python code/fix_stage3_status.py
```

阶段四建模与评估：

```powershell
D:/Anaconda3/python.exe code/10_data_cleaning_and_sample.py

D:/Anaconda3/python.exe code/11_feature_engineering.py --max-features 300 --max-text-chars 4000 --text-workers 4 --ngram-max 3 --progress-every 500

D:/Anaconda3/python.exe code/12_model_training.py

D:/Anaconda3/python.exe code/13_model_evaluation.py
```

阶段五情绪特征与增量评估：

```powershell
# 一键运行阶段五全量流程（若环境可加载 FinBERT，则运行真实 FinBERT；如需强制词典方案，可在 14 脚本加 --fallback-dictionary）
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/run_stage5_full.ps1

# 或分步运行
D:/Anaconda3/python.exe code/14_finbert_sentiment_features.py --max-text-chars 8000 --max-sentences-per-doc 30 --batch-size 4 --progress-every 500
D:/Anaconda3/python.exe code/15_merge_finbert_features.py
D:/Anaconda3/python.exe code/16_train_models_with_finbert.py
```

阶段四小样本调试：

注意：以下命令会覆盖阶段四同名输出文件，仅用于重新调试脚本；调试后如需恢复全量结果，必须重新运行上面的阶段四全量流程。

```powershell
D:/Anaconda3/python.exe code/10_data_cleaning_and_sample.py --max-samples 100
D:/Anaconda3/python.exe code/11_feature_engineering.py --max-samples 100 --max-features 300 --max-text-chars 4000 --text-workers 4 --ngram-max 3 --progress-every 50
D:/Anaconda3/python.exe code/12_model_training.py --max-samples 100
D:/Anaconda3/python.exe code/13_model_evaluation.py --max-samples 100
```

## 项目日志

阶段说明见：

```text
docs/6月8日-6月10日任务完成说明.md
docs/6月11日-6月14日任务完成说明.md
docs/6月10日-全A股巨潮抓取与合并完成说明.md
docs/阶段二-ST标签与建模数据集完成说明.md
docs/阶段三-年报PDF下载与文本抽取完成说明.md
docs/阶段四-特征工程与模型评估完成说明.md
docs/阶段五-FinBERT情绪特征完成说明.md
docs/阶段六-可解释性与案例分析完成说明.md
docs/阶段八-论文润色与终稿质量检查完成说明.md
docs/数据字段说明.md
docs/复现说明.md
docs/最终提交清单.md
```

## 阶段六最终结果

阶段六完成模型可解释性、SHAP、阈值分析、典型案例筛选和论文表格整理。运行命令如下：

```powershell
D:/Anaconda3/python.exe code/17_model_explainability.py --shap-sample-size 500
D:/Anaconda3/python.exe code/18_threshold_and_case_analysis.py
D:/Anaconda3/python.exe code/19_prepare_paper_tables.py
```

阶段六新增脚本：

| 脚本 | 作用 |
| --- | --- |
| `code/17_model_explainability.py` | 环境预检、模型内置/系数重要性、特征组重要性和 SHAP summary plot |
| `code/18_threshold_and_case_analysis.py` | 2024 测试集阈值分析、典型案例筛选和案例解释材料 |
| `code/19_prepare_paper_tables.py` | 论文可用表格和图表索引整理 |

核心结论：

1. `shap` 已安装并成功运行，`fused_model_with_finbert` 在 2024 测试集抽样 500 行上生成 SHAP 解释。
2. 默认 0.50 阈值下，`financial_model` 仍是 F1 最优模型；但阈值调优后，`fused_model_with_finbert` 在 0.30 阈值下 F1=0.3969，高于财务模型在 0.75 阈值下的 F1=0.3761。
3. 融合模型的组重要性中，TF-IDF 占 0.4820，财务特征占 0.3131，风险词典占 0.1869，FinBERT 情绪占 0.0180。FinBERT 情绪提供有限增量，但不能替代财务指标。
4. SHAP 前列特征包括 `risk_special_treatment_count`、`risk_total_count`、`risk_special_treatment_per_10k`、`fin_roa`、`fin_net_margin` 等，说明风险词和财务质量指标共同驱动融合模型判断。

阶段六主要输出：

| 类型 | 文件 |
| --- | --- |
| 环境预检 | `outputs/logs/stage6_explainability_environment_check.csv` |
| 特征重要性 | `outputs/results/stage6_feature_importance_with_finbert.csv` |
| 特征组重要性 | `outputs/results/stage6_feature_group_importance.csv` |
| SHAP 重要性 | `outputs/results/stage6_shap_importance.csv` |
| 阈值分析 | `outputs/results/stage6_threshold_analysis.csv`、`outputs/results/stage6_best_thresholds.csv` |
| 典型案例 | `outputs/results/stage6_selected_cases.csv`、`outputs/results/stage6_case_analysis_notes.md` |
| 论文表格 | `outputs/results/paper_table_sample_summary.csv`、`outputs/results/paper_table_model_results.csv`、`outputs/results/paper_table_ablation_results.csv`、`outputs/results/paper_table_threshold_results.csv`、`outputs/results/paper_table_case_summary.csv` |
| 图表索引 | `outputs/results/paper_artifact_index.csv` |
| 图像 | `outputs/figures/stage6_top_feature_importance.png`、`outputs/figures/stage6_feature_group_importance.png`、`outputs/figures/stage6_shap_summary.png`、`outputs/figures/stage6_threshold_f1_curve.png`、`outputs/figures/stage6_precision_recall_tradeoff.png` |

## 重要原则

本项目不使用演示数据，不编造 ST 标签，不编造模型结果。若公开接口、网络或权限导致某类数据无法获取，必须在日志和论文中说明，并调整样本范围或数据源。

巨潮资讯抓取中，部分北交所股票存在查询代码与公告返回代码不一致的情况。最终合并文件以模型股票池代码 `stock_code` 为主，同时保留巨潮返回代码 `cninfo_stock_code` 供追溯。

基础建模数据集的财务特征使用 `feature_year = label_year - 1` 的年度财务报表，避免使用标签年度之后的信息。缺失财务数据不补造数值，缺失率已写入 `outputs/results/modeling_dataset_base_quality_checks.csv`。

年报 PDF 下载的 173 个失败项（集中在 2024 年及部分创业板早期年份）和 691 个抽取缺失项已在状态表和错误日志中记录，后续建模时将自然排除对应样本，不做数值填充。PDF 文本抽取使用 pymupdf（快速 C 引擎），文本文件统一存储在 Google Drive（`G:\我的云端硬盘\金融数据挖掘\年报文本\`），按 `{stock_code}_{report_year}_{announcementId}.txt` 命名，与建模数据集通过 `stock_code + report_year` 对齐。
## 阶段七最终整理

阶段七已完成论文初稿、论文表格汇总、图表清单、数据字段说明、复现说明和最终提交清单整理。新增脚本 `code/20_prepare_final_paper_assets.py` 会基于既有真实结果文件进行资产预检和文档生成，不重跑 FinBERT、特征工程或模型训练。

阶段七新增输出：

| 数据 | 文件 | 说明 |
| --- | --- | --- |
| 论文初稿 | `paper/基于年报文本挖掘与机器学习的A股上市公司ST风险预警研究.md` | 基于真实 CSV 和 PNG 整理的课程论文 Markdown 初稿 |
| 论文表格 | `paper/论文表格汇总.md` | 将论文相关 CSV 转为 Markdown 表格 |
| 图表清单 | `paper/论文图表清单.md` | 汇总可引用图像和论文位置 |
| 字段说明 | `docs/数据字段说明.md` | 解释主键、标签、财务、风险词典、TF-IDF 和 FinBERT 字段 |
| 复现说明 | `docs/复现说明.md` | 按阶段列出命令、输入输出和重跑注意事项 |
| 提交清单 | `docs/最终提交清单.md` | 按课程提交视角整理保留和可选材料 |
| 资产预检 | `outputs/logs/stage7_paper_asset_check.csv` | 检查论文表格、图像和案例材料是否存在且非空 |
| 预检摘要 | `outputs/results/stage7_paper_asset_summary.csv` | 阶段七资产预检统计 |

阶段七核心口径：默认 0.50 阈值下财务模型 F1 最优；文本特征和风险词典对融合模型解释有贡献；FinBERT 情绪特征提供有限增量但不能替代财务指标；阈值调优后融合模型 F1 可高于财务模型；漏判与误报案例需要在论文中诚实说明模型边界。

## 阶段八论文润色与终稿质量检查

阶段八已按照 `项目大纲.md` 的高分版要求，对论文初稿进行学术化润色和结构补强。该阶段未重跑模型或特征工程，全部样本、指标、图表和案例数值仍来自已有真实输出文件。

阶段八主要输出：

| 数据 | 文件 | 说明 |
| --- | --- | --- |
| 润色后论文 | `paper/基于年报文本挖掘与机器学习的A股上市公司ST风险预警研究.md` | 在原文处改写为正式课程报告 |
| 完成说明 | `docs/阶段八-论文润色与终稿质量检查完成说明.md` | 记录本阶段修改内容、核心结论和人工待检查事项 |

阶段八补强内容包括：摘要、引言、文献综述、数据来源与样本构造、变量设计、模型方法、实证结果、可解释性与案例分析、阈值分析、结论与局限、参考文献和附录。论文继续保留审慎结论：财务指标是 ST 风险预警的核心信息来源，年报文本和 FinBERT 情绪特征提供补充价值，其中 FinBERT 为有限增量而非决定性改进。
