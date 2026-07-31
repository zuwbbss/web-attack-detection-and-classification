"""Threat Intel Agent 入口（供 Orchestrator 调用）"""
from agents.threat_intel.graph import build_threat_intel_graph

_threat_intel_graph = None


def get_threat_intel_graph():
    global _threat_intel_graph
    if _threat_intel_graph is None:
        _threat_intel_graph = build_threat_intel_graph()
    return _threat_intel_graph


async def invoke_threat_intel(payload: dict) -> dict:
    graph = get_threat_intel_graph()
    result = await graph.ainvoke(payload)
    return {
        "content": result.get("llm_summary", ""),
        "structured_output": {
            "llm_summary": result.get("llm_summary", ""),
            "intel_results": result.get("intel_results", []),
        },
        "metadata": {"agent": "threat_intel"},
    }
