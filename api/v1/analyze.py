"""分析 API — Analyze Agent"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

router = APIRouter()


class AnalyzeRequest(BaseModel):
    method: Optional[str] = "GET"
    url: Optional[str] = "/"
    user_agent: Optional[str] = ""
    refer: Optional[str] = ""
    body: Optional[str] = ""
    detection_result: Optional[dict] = None


@router.post("/")
async def analyze(req: AnalyzeRequest):
    """对 HTTP 请求进行攻击深度分析（若未传检测结果则先自动检测）"""
    from main import orchestrator
    from agent_core.orchestrator import AgentRequest, AgentType

    # 如果没传 detection_result，先自动检测
    detection_result = req.detection_result
    if not detection_result:
        detect_req = AgentRequest(
            agent_type=AgentType.DETECTION,
            payload=req.model_dump(exclude={"detection_result"}),
        )
        detect_resp = await orchestrator.route(detect_req)
        if not detect_resp.success:
            raise HTTPException(status_code=500, detail="检测失败")
        detection_result = detect_resp.structured or {}

    analyze_req = AgentRequest(
        agent_type=AgentType.ANALYZE,
        payload={
            "detection_result": detection_result,
            "request_data": req.model_dump(exclude={"detection_result"}),
        },
    )
    response = await orchestrator.route(analyze_req)
    if not response.success:
        raise HTTPException(status_code=500, detail=response.error_msg)
    return {
        "success": True,
        "analysis_report": response.content,
        "key_findings": (response.structured or {}).get("key_findings", []),
    }
