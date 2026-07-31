"""Report Agent 状态定义"""
from typing import Optional
from typing_extensions import TypedDict


class ReportState(TypedDict):
    detection: Optional[dict]
    analysis: Optional[dict]
    threat_intel: Optional[dict]
    request_data: Optional[dict]

    report_markdown: Optional[str]
    report_json: Optional[dict]
    severity: Optional[str]
    risk_score: Optional[float]
