"""Investigate Agent 状态定义"""
from typing import Optional, Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class InvestigateState(TypedDict):
    """交互式攻击溯源状态机"""

    # ── 对话历史 ──
    messages: Annotated[list[BaseMessage], add_messages]

    # ── 会话信息 ──
    session_id: str
    request_id: str

    # ── 上下文数据（从 Detection/Analyze/Report Agent 注入）──
    detection_result: Optional[dict]
    analysis_report: Optional[str]
    report_markdown: Optional[str]

    # ── 阶段控制 ──
    current_stage: int                # 1-5
    stages_completed: list[int]
    stage_data: dict                  # 每个阶段的产出

    # ── 攻击者画像 ──
    attacker_ip: Optional[str]
    attacker_profile: Optional[dict]

    # ── 控制标记 ──
    error_msg: Optional[str]
