"""Report Agent — LangGraph 状态图"""
from langgraph.graph import StateGraph, START, END
from agents.report.state import ReportState
from agents.report.nodes import generate_report_node


def build_report_graph():
    builder = StateGraph(ReportState)
    builder.add_node("generate_report", generate_report_node)
    builder.add_edge(START, "generate_report")
    builder.add_edge("generate_report", END)
    return builder.compile()
