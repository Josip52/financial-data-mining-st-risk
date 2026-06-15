# 阶段二 ST 标签与建模数据集完成说明

## 一、完成结论

阶段二收尾已完成：基于已完成的全量巨潮风险警示公告、模型股票池当前简称和可用历史名称记录，构造了 2019-2024 年全量年度 ST 标签，并合并 `label_year - 1` 年度财务报表生成基础建模数据集。

本阶段不使用模拟数据，不人工编造 ST 标签，不覆盖已经完成的 `full_*_merged` 文件。北交所或历史代码差异仍以模型股票池代码 `stock_code` 为建模主键，巨潮返回代码保留在证据表中用于追溯。

## 二、运行脚本

新增脚本：

```powershell
python code/08_build_full_st_labels_and_modeling_base.py
```

该脚本只读取本地已完成数据源：

```text
data/processed/stock_universe_clean.csv
data/processed/financial_statements_wide_clean.csv
data/processed/full_risk_warning_announcements_merged.csv
data/processed/full_cninfo_stock_code_mapping.csv
data/processed/st_label_evidence.csv
data/processed/sample_20_name_change_records.csv
```

说明：`data/processed/full_cninfo_crawl_status.csv` 只是主线分片状态文件，不能用于判断全量覆盖。本阶段继续以 `data/processed/full_cninfo_crawl_status_merged.csv` 作为全量抓取完成度依据。

## 三、ST 标签构造口径

标签年份覆盖：

```text
2019, 2020, 2021, 2022, 2023, 2024
```

主键：

```text
stock_code + label_year
```

证据来源优先使用：

1. `full_risk_warning_announcements_merged.csv` 中“特别处理和退市”公告。
2. 股票当前简称中出现 `ST` 或 `*ST`。
3. 可用历史简称/名称变更记录。
4. 旧版 `st_label_evidence.csv` 仅作逻辑参考，不直接覆盖全量标签。

公告标题分类规则：

1. “被实施”“被实行”“实施”“实行”“叠加”“继续实施”“股票简称 ST”“终止上市”“退市整理”等风险警示相关标题，作为正向实施或存续证据。
2. “撤销”“取消”“申请撤销”“解除”等标题不作为新增 ST 实施证据。
3. 撤销公告仅用于辅助判断当年曾处于风险警示状态，或作为风险警示结束的时间线依据。
4. 若某年存在实施公告，后续年度会延续为 ST 状态，直到撤销公告所在年度；撤销年度按“当年曾处于风险警示”处理，撤销后的下一年不继续延续。
5. 当前简称包含 ST 的公司只将该证据用于最新标签年 2024，不倒推历史年份。

## 四、输出文件

新增输出：

| 文件 | 记录数 | 说明 |
| --- | ---: | --- |
| `data/processed/st_label_evidence_full.csv` | 3101 | 全量标签证据表，含 `evidence_type`、`evidence_title`、`evidence_date`、`evidence_source`、`announcement_url` |
| `data/processed/st_label_yearly_full.csv` | 32628 | 年度标签表，覆盖 5438 家公司 × 6 年 |
| `data/processed/modeling_dataset_base.csv` | 32628 | 基础建模数据集，以 `stock_code + label_year` 为主键 |
| `outputs/results/st_label_full_quality_checks.csv` | 20 | ST 标签质量检查与年度正负样本统计 |
| `outputs/results/modeling_dataset_base_quality_checks.csv` | 105 | 建模数据集质量检查与财务字段缺失率 |

年度 ST 正样本分布：

| label_year | ST 正样本 | 非 ST 样本 | 总样本 |
| ---: | ---: | ---: | ---: |
| 2019 | 33 | 5405 | 5438 |
| 2020 | 72 | 5366 | 5438 |
| 2021 | 128 | 5310 | 5438 |
| 2022 | 144 | 5294 | 5438 |
| 2023 | 130 | 5308 | 5438 |
| 2024 | 342 | 5096 | 5438 |

全期 ST 正样本合计 849 条。

## 五、建模数据集口径

基础建模数据集字段至少包含：

```text
stock_code
stock_name
label_year
feature_year
is_st
label_evidence_count
财务报表宽表字段
```

财务特征使用：

```text
feature_year = label_year - 1
```

因此：

| label_year | 使用财务年份 |
| ---: | ---: |
| 2019 | 2018 |
| 2020 | 2019 |
| 2021 | 2020 |
| 2022 | 2021 |
| 2023 | 2022 |
| 2024 | 2023 |

该口径避免使用标签年度之后的信息。财务数据缺失不填补、不编造，保留为空；缺失率按字段写入 `outputs/results/modeling_dataset_base_quality_checks.csv`。其中 `report_date` 缺失 2293 行，对应基础财务记录未覆盖的股票-年份组合。

## 六、质量检查结果

ST 标签关键检查：

| 检查项 | 结果 |
| --- | --- |
| 覆盖 5438 × 6 年 | pass，32628 行 |
| `stock_code + label_year` 唯一 | pass，重复 0 |
| `is_st = 1` 均有证据 | pass，无证据正样本 0 |
| 标签年份仅 2019-2024 | pass |
| 使用全量风险公告 | 1638 条 |

建模数据集关键检查：

| 检查项 | 结果 |
| --- | --- |
| 建模数据集行数 | pass，32628 行 |
| `stock_code + label_year` 唯一 | pass，重复 0 |
| 正负样本年度统计 | 已写入质量检查表 |
| 财务字段缺失率 | 已按字段写入质量检查表 |

## 七、限制与后续工作

当前基础版建模数据集尚未纳入年报 PDF 文本特征、行业分类控制变量和外部数据库校验结果。ST 标签主要依据巨潮公告标题、当前简称和可用历史名称记录构造，建议后续在论文中说明口径，并在条件允许时使用 CSMAR、LSEG、Tushare 或人工抽样进行交叉验证。
