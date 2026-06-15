from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
LOG_DIR = OUTPUT_DIR / "logs"
RESULT_DIR = OUTPUT_DIR / "results"


SAMPLE_STOCKS = [
    {"stock_code": "000001", "stock_name": "平安银行", "market": "沪深京"},
    {"stock_code": "000002", "stock_name": "万科A", "market": "沪深京"},
    {"stock_code": "000063", "stock_name": "中兴通讯", "market": "沪深京"},
    {"stock_code": "000333", "stock_name": "美的集团", "market": "沪深京"},
    {"stock_code": "000651", "stock_name": "格力电器", "market": "沪深京"},
    {"stock_code": "000725", "stock_name": "京东方A", "market": "沪深京"},
    {"stock_code": "000858", "stock_name": "五粮液", "market": "沪深京"},
    {"stock_code": "002027", "stock_name": "分众传媒", "market": "沪深京"},
    {"stock_code": "002142", "stock_name": "宁波银行", "market": "沪深京"},
    {"stock_code": "002230", "stock_name": "科大讯飞", "market": "沪深京"},
    {"stock_code": "002594", "stock_name": "比亚迪", "market": "沪深京"},
    {"stock_code": "300015", "stock_name": "爱尔眼科", "market": "沪深京"},
    {"stock_code": "300059", "stock_name": "东方财富", "market": "沪深京"},
    {"stock_code": "300750", "stock_name": "宁德时代", "market": "沪深京"},
    {"stock_code": "600000", "stock_name": "浦发银行", "market": "沪深京"},
    {"stock_code": "600030", "stock_name": "中信证券", "market": "沪深京"},
    {"stock_code": "600036", "stock_name": "招商银行", "market": "沪深京"},
    {"stock_code": "600519", "stock_name": "贵州茅台", "market": "沪深京"},
    {"stock_code": "600900", "stock_name": "长江电力", "market": "沪深京"},
    {"stock_code": "601318", "stock_name": "中国平安", "market": "沪深京"},
]


REPORT_START_DATE = "20180101"
REPORT_END_DATE = "20250430"
REPORT_CATEGORY = "年报"
FINANCIAL_REPORT_DATES = ["20231231", "20221231", "20211231", "20201231", "20191231", "20181231"]
LABEL_YEARS = [2019, 2020, 2021, 2022, 2023, 2024]
BATCH_REPORT_START_DATE = "20180101"
BATCH_REPORT_END_DATE = "20250430"
RISK_WARNING_START_DATE = "20190101"
RISK_WARNING_END_DATE = "20241231"

RAW_FINANCIAL_DIR = RAW_DIR / "financial_statements"
RAW_CNINFO_DIR = RAW_DIR / "cninfo"


def ensure_directories() -> None:
    for path in [
        RAW_DIR,
        RAW_FINANCIAL_DIR,
        RAW_CNINFO_DIR,
        INTERIM_DIR,
        PROCESSED_DIR,
        OUTPUT_DIR,
        LOG_DIR,
        RESULT_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
