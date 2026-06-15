# 阶段三 年报 PDF 下载与文本抽取完成说明

## 一、完成结论

阶段三已实现年报 PDF 下载与文本抽取的完整流程，并通过小批量测试验证。脚本支持断点续跑、失败重试和完整的状态追踪，可安全推进到全量 33509 条年报下载。

本阶段不使用模拟 PDF，不编造 PDF 文本，不覆盖阶段二输出。

## 二、PDF 下载 URL 解析规律

通过多次实验探查，发现 CNINFO 年报 PDF 的直接下载 URL 规则为：

```
http://static.cninfo.com.cn/finalpage/{announcementTime-日期部分}/{announcementId}.PDF
```

例如：
- 详情页：`http://www.cninfo.com.cn/new/disclosure/detail?stockCode=000002&announcementId=1204519141&orgId=gssz0000002&announcementTime=2018-03-27`
- PDF 地址：`http://static.cninfo.com.cn/finalpage/2018-03-27/1204519141.PDF`

已验证多个年份和公司的 PDF 均可通过该规则直接下载，无需从详情页抓取。

## 三、新增脚本

| 脚本 | 说明 |
| --- | --- |
| `code/09_download_and_extract_annual_reports.py` | 年报 PDF 下载与文本抽取主脚本 |
| `code/probe_pdf_url.py` | PDF URL 探查脚本（已保留备查） |

## 四、脚本参数

```powershell
# 小批量测试
python code/09_download_and_extract_annual_reports.py --max-files 10 --start-year 2019 --end-year 2019

# 仅下载，100 个文件
python code/09_download_and_extract_annual_reports.py --max-files 100 --download-only

# 仅抽取已下载 PDF 的文本
python code/09_download_and_extract_annual_reports.py --extract-only

# 重试失败项
python code/09_download_and_extract_annual_reports.py --retry-failed --max-files 500

# 仅质量检查
python code/09_download_and_extract_annual_reports.py --quality-only

# 全量运行（慎用 — 33509 个文件，需大量时间和磁盘空间）
python code/09_download_and_extract_annual_reports.py --sleep 0.5
```

参数说明：
- `--max-files N`：最多处理 N 个文件（0=不限制）
- `--start-year Y` / `--end-year Y`：按 report_year 过滤
- `--sleep S`：下载间隔秒数（默认 0.5）
- `--retry-failed`：重新处理之前失败的项
- `--download-only`：仅下载 PDF
- `--extract-only`：仅从已有 PDF 抽取文本
- `--quality-only`：仅运行质量检查

## 五、输出文件

| 文件 | 说明 |
| --- | --- |
| `data/raw/annual_reports_pdf/` | 下载的 PDF 原文，命名 `{stock_code}_{report_year}_{announcementId}.pdf` |
| `data/processed/annual_reports_text/` | 抽取的文本，命名 `{stock_code}_{report_year}_{announcementId}.txt` |
| `data/processed/annual_report_pdf_download_status.csv` | PDF 下载状态表 |
| `data/processed/annual_report_text_extract_status.csv` | 文本抽取状态表 |
| `outputs/logs/annual_report_pdf_download_errors.csv` | PDF 下载失败日志 |
| `outputs/logs/annual_report_text_extract_errors.csv` | 文本抽取失败日志 |
| `outputs/results/annual_report_pdf_text_quality_checks.csv` | 阶段三质量检查 |

### 状态表字段

下载/抽取状态表均包含：
- `stock_code`, `stock_name`, `report_year`
- `announcement_title`, `announcement_date`, `announcement_url`
- `pdf_url` — 解析出的实际 PDF 下载地址
- `pdf_path` / `text_path` — 本地文件路径
- `status` — `downloaded` / `extracted` / `failed`
- `error_type` — 失败原因分类
- `error_message` — 详细错误信息
- `file_size` — PDF 文件大小（字节）
- `text_length` — 抽取文本长度（字符数）
- `run_time` — 处理时间戳

### 失败原因分类

- `pdf_url_not_found` — 无法从详情页 URL 解析 announcementId 或日期
- `request_failed` — HTTP 请求非 200
- `not_pdf_response` — 响应不是有效 PDF
- `file_too_small` — 下载文件小于 30KB 阈值
- `timeout` — 请求超时
- `connection_error` — 网络连接错误
- `download_exception` — 其他下载异常
- `pdf_parse_failed` — PDF 解析失败
- `pdf_file_missing` — PDF 本地文件不存在
- `empty_text` — 解析出空文本
- `text_too_short` — 文本少于 50 字符
- `pdfplumber_not_available` — pdfplumber 库未安装

## 六、小批量测试结果

测试参数：`--max-files 10 --start-year 2019 --end-year 2019`

| 指标 | 结果 |
| --- | --- |
| 输入年报链接（全量） | 33509 |
| 筛选后（2019 年） | 3508 |
| 本次测试数量 | 10 |
| 下载成功 | 10 / 10 |
| 文本抽取成功 | 10 / 10 |
| 下载失败 | 0 |
| 抽取失败 | 0 |
| PDF 文件总大小 | 85.8 MB |
| 文本文件总大小 | 4.2 MB |
| 平均文本长度 | ~199,000 chars |
| 最小文本长度 | 119,886 chars |
| 最大文本长度 | 395,180 chars |

## 七、断点续跑机制

1. 每次运行前读取已有状态表，跳过 `status == "downloaded"` 或 `status == "extracted"` 的记录。
2. 使用 `--retry-failed` 可重新处理失败项。
3. 状态表和错误日志持续合并累积，不覆盖历史记录。
4. `--extract-only` 可从已有 PDF 文件抽取文本而不重新下载。
5. PDF 文件存在且大于 30KB 阈值时自动跳过（防止重新下载）。

## 八、推荐后续执行策略

1. **分年执行**：从 2019 年开始逐步推进到 2024 年，降低单次运行风险。
2. **预估磁盘空间**：10 个 2019 年 PDF 约 86 MB，按此比例 33509 个 PDF 约需 280 GB，建议预留 300-350 GB。
3. **网络带宽**：每个 PDF 1-25 MB，建议 `--sleep 0.5` 或更大以避免被 CNINFO 限速。
4. **分多天运行**：可以暂停后改天继续，脚本自动跳过已完成项。

```powershell
# 推荐分年执行方式
python code/09_download_and_extract_annual_reports.py --start-year 2019 --end-year 2019 --sleep 1
python code/09_download_and_extract_annual_reports.py --start-year 2020 --end-year 2020 --sleep 1
python code/09_download_and_extract_annual_reports.py --start-year 2021 --end-year 2021 --sleep 1
# ... 依此类推
```

## 九、限制与后续工作

1. 文本抽取依赖 pdfplumber，对扫描版 PDF（无文本层）提取效果有限。如发现大量扫描件，可追加 OCR 方案。
2. 当前未对 PDF 文本进行中文分词或清洗，这些属于后续特征工程阶段（阶段四）。
3. 北交所部分股票的 announcement_url 与标准规则一致，应可正常工作，如出现 `pdf_url_not_found` 需单独排查。
4. 阶段四可将 `annual_reports_text/` 中的文本与 `modeling_dataset_base.csv` 按 `stock_code + report_year` 合并，进行文本特征建模。
