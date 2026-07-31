"""Report Agent 报告模板"""
REPORT_TEMPLATE = """# Web 攻击检测与安全分析报告

## 基本信息
- **检测时间**: {timestamp}
- **请求方法**: {method}
- **访问路径**: {url}
- **检测引擎**: {model_type}

## 检测结论
- **攻击类型**: {attack_type}
- **危害等级**: {severity}
- **置信度**: {confidence:.2%}
- **规则调整**: {rule_adjusted}

## 攻击信号
{signals}

## 深度分析
{analysis}

## 威胁情报关联
{threat_intel}

## 类别概率分布
{prob_distribution}

## 修复建议
{repair_advice}

---

*报告由 Security Agent 自动生成*
"""
