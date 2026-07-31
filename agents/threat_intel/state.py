"""Threat Intel Agent 状态定义"""
from typing import Optional
from typing_extensions import TypedDict


class ThreatIntelState(TypedDict):
    query: str                          # 检索 query
    attack_type: Optional[str]          # 攻击类型过滤
    detection_result: Optional[dict]    # 检测结果（上下文）

    intel_results: list                 # 情报检索结果
    llm_summary: Optional[str]          # LLM 对检索结果的总结

    error_msg: Optional[str]
