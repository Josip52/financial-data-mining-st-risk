# 阶段六典型案例解释材料

## 正确识别ST：步步高（002251）

- 样本口径：特征年份 2023，标签年份 2024，真实标签 is_st=1。
- 模型概率：financial_model=0.9868，fused_model_with_finbert=0.8328，0.50 阈值预测=1。
- 关键财务信号：fin_gross_margin=0.6942; fin_expense_ratio=4.146; fin_current_ratio_proxy=-0.9833; fin_receivable_asset_ratio=-1.26; fin_inventory_asset_ratio=-1.06
- 文本/FinBERT 信号：text_available=1，negative_mean=0.0730，positive_mean=0.0037，sentiment_score_mean=-0.0693；风险词：risk_going_concern_count=3.726; risk_going_concern_per_10k=3.726; risk_total_count=1.95; risk_total_per_10k=1.95; risk_uncertainty_count=1.689; risk_uncertainty_per_10k=1.689
- 年报公告：2023年年度报告；链接：http://www.cninfo.com.cn/new/disclosure/detail?stockCode=002251&announcementId=1219924931&orgId=9900004894&announcementTime=2024-04-30 00:00:00
- ST 标签证据：cninfo_positive_event | 关于公司股票被叠加实施其他风险警示的公告 || 关于公司股票交易撤销退市风险警示并继续被实施其他风险警示暨临时停牌的公告 | 2024-04-30 || 2024-10-15 | cninfo_via_akshare_full_crawl

简短解释：该案例中融合模型给出较高风险概率，财务指标和文本风险信号共同指向较高 ST 风险，适合作为模型可识别财务困境样本的例证。

## 漏判ST：*ST天宜（688033）

- 样本口径：特征年份 2023，标签年份 2024，真实标签 is_st=1。
- 模型概率：financial_model=0.3473，fused_model_with_finbert=0.0000，0.50 阈值预测=0。
- 关键财务信号：fin_gross_margin=-0.05814; fin_expense_ratio=-0.4462; fin_current_ratio_proxy=-0.3962; fin_receivable_asset_ratio=0.004102; fin_inventory_asset_ratio=-0.1716
- 文本/FinBERT 信号：text_available=1，negative_mean=0.0939，positive_mean=0.0032，sentiment_score_mean=-0.0907；风险词：risk_audit_opinion_per_10k=1.253; risk_audit_opinion_count=1.253; risk_text_length=0.7392; risk_uncertainty_count=0.5463; risk_uncertainty_per_10k=0.5463; risk_total_count=0.1926
- 年报公告：北京天宜上佳高新材料股份有限公司2023年年度报告；链接：http://www.cninfo.com.cn/new/disclosure/detail?stockCode=688033&announcementId=1219882750&orgId=9900039155&announcementTime=2024-04-27
- ST 标签证据：current_stock_name_contains_st | *ST天宜 | stock_universe_clean_current_name

简短解释：该案例真实为 ST 但模型概率偏低，说明部分 ST 事件可能并未在上一年度财务或年报文本特征中充分提前暴露，论文中应将其作为模型边界说明。

## 误报非ST：遥望科技（002291）

- 样本口径：特征年份 2023，标签年份 2024，真实标签 is_st=0。
- 模型概率：financial_model=0.7902，fused_model_with_finbert=0.6760，0.50 阈值预测=1。
- 关键财务信号：fin_gross_margin=-1.608; fin_expense_ratio=-0.04514; fin_current_ratio_proxy=-0.3979; fin_receivable_asset_ratio=0.1078; fin_inventory_asset_ratio=-0.5311
- 文本/FinBERT 信号：text_available=1，negative_mean=0.0717，positive_mean=0.0037，sentiment_score_mean=-0.0680；风险词：risk_special_treatment_count=2.521; risk_special_treatment_per_10k=2.521; risk_total_count=1.071; risk_total_per_10k=1.071; risk_text_length=0.7392
- 年报公告：2023年年度报告；链接：http://www.cninfo.com.cn/new/disclosure/detail?stockCode=002291&announcementId=1219917492&orgId=9900007969&announcementTime=2024-04-30
- ST 标签证据：

简短解释：该案例真实非 ST 但模型概率较高，可能反映财务或文本风险信号偏强但未转化为 ST 结果，适合用于说明高召回预警会带来误报成本。

## 文本/FinBERT增量信号：永安林业（000663）

- 样本口径：特征年份 2023，标签年份 2024，真实标签 is_st=0。
- 模型概率：financial_model=0.0523，fused_model_with_finbert=0.4845，0.50 阈值预测=0。
- 关键财务信号：fin_gross_margin=0.7599; fin_expense_ratio=-0.4647; fin_current_ratio_proxy=-0.1212; fin_receivable_asset_ratio=-1.286; fin_inventory_asset_ratio=1.439
- 文本/FinBERT 信号：text_available=1，negative_mean=0.0718，positive_mean=0.0039，sentiment_score_mean=-0.0679；风险词：risk_special_treatment_count=2.521; risk_special_treatment_per_10k=2.521; risk_total_count=1.071; risk_total_per_10k=1.071; risk_text_length=0.7392
- 年报公告：2023年年度报告（更正后）；链接：http://www.cninfo.com.cn/new/disclosure/detail?stockCode=000663&announcementId=1220377634&orgId=gssz0000663&announcementTime=2024-06-18
- ST 标签证据：

简短解释：该案例中融合模型相对财务模型概率上升，说明文本或 FinBERT 情绪提供了有限增量信号；表述时应强调补充价值，而不是替代财务指标。
