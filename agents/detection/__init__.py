"""Detection Agent 入口（供 Orchestrator 调用）"""
from agents.detection.graph import build_detection_graph

_detection_graph = None


def get_detection_graph():
    global _detection_graph
    if _detection_graph is None:
        _detection_graph = build_detection_graph()
    return _detection_graph


async def invoke_detection(payload: dict) -> dict:
    """Detection Agent 调用入口（供 Orchestrator 使用）"""
    graph = get_detection_graph()
    state = {
        "raw_request": payload,
        "model_type": payload.get("model_type", "ensemble"),
        "class_probabilities": [],
        "fallback_used": False,
        "rule_adjusted": False,
    }
    result = await graph.ainvoke(state)
    return {
        "content": f"检测完成：{result.get('pred_name', 'unknown')}（置信度：{result.get('confidence', 0):.2%}）",
        "structured_output": {
            "pred_label": result.get("pred_label"),
            "pred_name": result.get("pred_name"),
            "confidence": result.get("confidence"),
            "class_probabilities": result.get("class_probabilities", []),
            "signals": result.get("signals", {}),
            "text": result.get("text", ""),
            "request_data": result.get("request_data", {}),
            "rule_adjusted": result.get("rule_adjusted", False),
            "fallback_used": result.get("fallback_used", False),
        },
        "metadata": {"model_type": state["model_type"]},
    }
