# 阶段五：FinBERT 情绪特征完成说明

完成日期：2026-06-15

## 一、阶段目标

阶段五的目标是在阶段四财务比率、风险词典和 TF-IDF 特征基础上，补充金融情绪特征，并评估其是否带来增量预测价值。

本阶段不覆盖阶段四核心产物，新增输出均使用 `finbert_` 或 `_with_finbert` 命名。

## 二、环境预检结果

环境预检输出见：

- `outputs/logs/stage5_finbert_environment_check.csv`

预检结论：

| 检查项 | 状态 |
| --- | --- |
| `cleaned_modeling_panel.csv` | pass |
| `feature_matrix_X.npz` | pass |
| `feature_labels_y.csv` | pass |
| `feature_names.csv` | pass |
| `transformers` | pass |
| `torch` | pass |
| FinBERT 模型加载 | pass |

本次真实 FinBERT 运行使用模型：

```text
yiyanghkust/finbert-tone-chinese
```

运行设备为 CPU，`gpu_used=False`。

## 三、运行脚本

新增脚本：

- `code/14_finbert_sentiment_features.py`
- `code/15_merge_finbert_features.py`
- `code/16_train_models_with_finbert.py`
- `scripts/run_stage5_full.ps1`

真实 FinBERT 全量运行命令：

```powershell
D:/Anaconda3/python.exe code/14_finbert_sentiment_features.py --max-text-chars 8000 --max-sentences-per-doc 30 --batch-size 4 --progress-every 500
D:/Anaconda3/python.exe code/15_merge_finbert_features.py
D:/Anaconda3/python.exe code/16_train_models_with_finbert.py
```

小样本验证命令：

```powershell
D:/Anaconda3/python.exe code/14_finbert_sentiment_features.py --max-samples 100 --output-suffix realfinbert_sample --max-text-chars 4000 --max-sentences-per-doc 10 --batch-size 4 --progress-every 20
```

运行日志：

- `outputs/logs/finbert_sentiment_run_log.csv`
- `outputs/results/finbert_feature_summary.csv`

## 四、情绪特征构造结果

情绪特征输出：

- `data/processed/finbert_sentiment_features.csv`
- `outputs/results/finbert_feature_summary.csv`

摘要结果：

| 指标 | 数值 |
| --- | ---: |
| 总样本数 | 32,628 |
| 成功读取文本样本数 | 21,133 |
| 实际输入 FinBERT 样本数 | 21,117 |
| 空文本或无有效片段样本数 | 11,511 |
| 缺失文本路径样本数 | 11,495 |
| 文件不可访问/OSError 样本数 | 0 |
| 方法 | `finbert` |
| 模型名称 | `yiyanghkust/finbert-tone-chinese` |
| FinBERT 模型是否加载 | True |
| 是否使用 GPU | False |
| 运行耗时 | 34,747.531 秒 |
| `max_text_chars` | 8,000 |
| `max_sentences_per_doc` | 30 |
| `batch_size` | 4 |

新增情绪特征共 10 个：

- `finbert_text_available`
- `finbert_sentence_count`
- `finbert_negative_mean`
- `finbert_neutral_mean`
- `finbert_positive_mean`
- `finbert_negative_max`
- `finbert_positive_max`
- `finbert_negative_share_050`
- `finbert_positive_share_050`
- `finbert_sentiment_score_mean`

## 五、特征合并结果

合并输出：

- `data/processed/feature_matrix_X_with_finbert.npz`
- `data/processed/feature_names_with_finbert.csv`
- `data/processed/feature_matrix_metadata_with_finbert.csv`
- `models/finbert_feature_preprocessor.pkl`
- `outputs/results/finbert_merge_summary.csv`

合并摘要：

| 指标 | 数值 |
| --- | ---: |
| 原始特征矩阵 | 32,628 行 × 335 列 |
| 情绪特征行数 | 32,628 |
| 匹配行数 | 32,628 |
| 缺失情绪特征行数 | 0 |
| 新增情绪特征数 | 10 |
| 合并后特征矩阵 | 32,628 行 × 345 列 |

## 六、模型对比结果

模型输出：

- `outputs/results/model_comparison_with_finbert.csv`
- `outputs/results/ablation_study_with_finbert.csv`
- `outputs/results/finbert_incremental_value.csv`
- `models/best_model_with_finbert.pkl`

时间切分保持阶段四一致：

- 训练集：2019-2022，共 21,752 行，ST 正例 377 行。
- 测试集：2024，共 5,438 行，ST 正例 342 行。

2024 测试集结果：

| 模型 | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| financial_model | 0.7872 | 0.1789 | 0.6637 | 0.2818 | 0.7973 | 0.2994 |
| fused_model_with_finbert | 0.9412 | 0.6375 | 0.1491 | 0.2417 | 0.8261 | 0.3746 |
| fused_model_without_finbert | 0.9421 | 0.7015 | 0.1374 | 0.2298 | 0.8169 | 0.3778 |
| text_model_without_finbert | 0.7529 | 0.1233 | 0.4795 | 0.1962 | 0.6693 | 0.1674 |
| finbert_only_model | 0.2471 | 0.0667 | 0.8450 | 0.1237 | 0.5158 | 0.0698 |

按 F1 排序，最佳模型仍为 `financial_model`。

## 七、增量价值结论

相对于 `fused_model_without_finbert`，`fused_model_with_finbert` 的变化为：

| 指标 | 增量 |
| --- | ---: |
| Accuracy | -0.0009 |
| Precision | -0.0640 |
| Recall | +0.0117 |
| F1 | +0.0119 |
| ROC-AUC | +0.0092 |
| PR-AUC | -0.0032 |

结论：真实 FinBERT 情绪特征对融合模型的 F1 和 ROC-AUC 有增量价值，说明其对风险排序和部分召回有帮助；但 Precision 与 PR-AUC 未提升，单独使用 FinBERT 情绪特征的预测能力也较弱。最终最佳 F1 仍来自财务模型。

## 八、论文写作建议

建议在论文中如实表述：

> 本文在财务指标、风险词典和 TF-IDF 特征基础上，进一步引入中文金融 FinBERT 模型 `yiyanghkust/finbert-tone-chinese`，对年报文本片段输出负面、中性和正面概率，并聚合为公司-年份层面的情绪特征。实验结果显示，加入 FinBERT 后融合模型的 F1 和 ROC-AUC 较不含 FinBERT 的融合模型有所提升，但 PR-AUC 与 Precision 未同步改善；整体而言，FinBERT 情绪特征提供了一定增量信息，但 ST 风险预警中最稳定的主信号仍来自财务指标。

该表述区分了“真实 FinBERT 情绪特征”和阶段四已有的风险词典/TF-IDF 文本特征，也避免夸大情绪特征的独立预测能力。
