"""Investigate Agent 入口（供 Orchestrator 调用）"""
from agents.investigate.graph import build_investigate_graph

_investigate_graph = None


def get_investigate_graph():
    global _investigate_graph
    if _investigate_graph is None:
        _investigate_graph = build_investigate_graph()
    return _investigate_graph


async def invoke_investigate(payload: dict) -> dict:
    """交互式溯源入口

    每次调用执行当前阶段并推进一阶段。
    通过 thread_id=session_id 持久化对话状态。
    """
    graph = get_investigate_graph()
    session_id = payload.get("session_id", "default")
    config = {"configurable": {"thread_id": session_id}}

    # 当前阶段由 checkpointer 持久化，不要在每次调用时覆盖
    state_input = {k: v for k, v in payload.items() if k != "current_stage"}
    result = await graph.ainvoke(state_input, config=config)

    return {
        "content": result["messages"][-1].content if result.get("messages") else "",
        "structured_output": {
            "current_stage": result.get("current_stage", 1),
            "stages_completed": result.get("stages_completed", []),
            "stage_data": result.get("stage_data", {}),
        },
        "metadata": {"agent": "investigate", "session_id": session_id},
    }
