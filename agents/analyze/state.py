"""Analyze Agent 状态定义"""
from typing import Optional
from typing_extensions import TypedDict


class AnalyzeState(TypedDict):
    detection_result: dict            # Detection Agent 的输出
    request_data: dict                # HTTP 请求数据

    analysis_report: Optional[str]    # LLM 生成的分析报告
    repair_advice: Optional[str]      # LLM 生成的修复建议
    key_findings: list                # 关键发现摘要

    error_msg: Optional[str]
