"""Threat Intel Agent — LangGraph 状态图"""
from langgraph.graph import StateGraph, START, END
from agents.threat_intel.state import ThreatIntelState
from agents.threat_intel.nodes import search_node, summarize_node


def build_threat_intel_graph():
    builder = StateGraph(ThreatIntelState)
    builder.add_node("search", search_node)
    builder.add_node("summarize", summarize_node)
    builder.add_edge(START, "search")
    builder.add_edge("search", "summarize")
    builder.add_edge("summarize", END)
    return builder.compile()
