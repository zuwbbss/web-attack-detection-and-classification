"""Analyze Agent 入口（供 Orchestrator 调用）"""
from agents.analyze.graph import build_analyze_graph

_analyze_graph = None


def get_analyze_graph():
    global _analyze_graph
    if _analyze_graph is None:
        _analyze_graph = build_analyze_graph()
    return _analyze_graph


async def invoke_analyze(payload: dict) -> dict:
    graph = get_analyze_graph()
    result = await graph.ainvoke(payload)
    return {
        "content": result.get("analysis_report", ""),
        "structured_output": {
            "analysis_report": result.get("analysis_report", ""),
            "key_findings": result.get("key_findings", []),
        },
        "metadata": {"agent": "analyze"},
    }
