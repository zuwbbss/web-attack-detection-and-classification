"""Report Agent 入口（供 Orchestrator 调用）"""
from agents.report.graph import build_report_graph

_report_graph = None


def get_report_graph():
    global _report_graph
    if _report_graph is None:
        _report_graph = build_report_graph()
    return _report_graph


async def invoke_report(payload: dict) -> dict:
    graph = get_report_graph()
    result = await graph.ainvoke(payload)
    return {
        "content": result.get("report_markdown", ""),
        "structured_output": {
            "report_markdown": result.get("report_markdown", ""),
            "report_json": result.get("report_json", {}),
            "severity": result.get("severity"),
            "risk_score": result.get("risk_score"),
        },
        "metadata": {"agent": "report"},
    }
