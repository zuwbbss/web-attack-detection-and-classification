"""Threat Intel Agent 提示词模板"""
INTEL_SUMMARY_PROMPT = """基于以下检索到的威胁情报，回答关于"{query}"的安全分析问题：

{intel_context}

请输出：
1. 检索到的情报与本查询的关联程度
2. 关键发现摘要
3. 需关注的 CVE/攻击模式
4. 参考这些情报的防御建议"""
