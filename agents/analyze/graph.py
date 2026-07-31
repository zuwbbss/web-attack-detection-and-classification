"""Analyze Agent — LangGraph 状态图"""
from langgraph.graph import StateGraph, START, END
from agents.analyze.state import AnalyzeState
from agents.analyze.nodes import analyze_node


def build_analyze_graph():
    builder = StateGraph(AnalyzeState)
    builder.add_node("analyze", analyze_node)
    builder.add_edge(START, "analyze")
    builder.add_edge("analyze", END)
    return builder.compile()
