"""Investigate Agent — LangGraph 状态机

交互式溯源：每次调用只执行当前阶段，transition 推进一个阶段。
通过 MemorySaver checkpointer 按 session_id 持久化对话状态。
"""
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from agents.investigate.state import InvestigateState
from agents.investigate.nodes import (
    stage1_overview, stage2_deep_dive, stage3_technical,
    stage4_defense, stage5_report, transition_node,
)

_STAGES = ("stage1", "stage2", "stage3", "stage4", "stage5")


def _route_by_stage(state: InvestigateState) -> str:
    stage = state.get("current_stage", 1)
    return f"stage{stage}"


def build_investigate_graph():
    builder = StateGraph(InvestigateState)

    builder.add_node("stage1", stage1_overview)
    builder.add_node("stage2", stage2_deep_dive)
    builder.add_node("stage3", stage3_technical)
    builder.add_node("stage4", stage4_defense)
    builder.add_node("stage5", stage5_report)
    builder.add_node("transition", transition_node)

    # START → 按当前阶段路由
    builder.add_conditional_edges(START, _route_by_stage, _STAGES)

    # stage1-4 执行后推进阶段；stage5 为终态
    for stage in _STAGES[:-1]:
        builder.add_edge(stage, "transition")
    builder.add_edge("transition", END)
    builder.add_edge("stage5", END)

    memory = MemorySaver()
    return builder.compile(checkpointer=memory)
