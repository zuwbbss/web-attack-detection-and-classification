"""溯源对话 API — Investigate Agent"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
from langchain_core.messages import HumanMessage

router = APIRouter()


class InvestigateRequest(BaseModel):
    session_id: str
    message: str
    detection_result: Optional[dict] = None
    analysis_report: Optional[str] = None
    attacker_ip: Optional[str] = "unknown"


class InvestigateResponse(BaseModel):
    session_id: str
    stage: int
    message: str
    stages_completed: list[int]


@router.post("/chat", response_model=InvestigateResponse)
async def investigate_chat(req: InvestigateRequest):
    """交互式攻击溯源对话（每次调用推进一个阶段）"""
    from main import orchestrator
    from agent_core.orchestrator import AgentRequest, AgentType

    payload = {
        "session_id": req.session_id,
        "detection_result": req.detection_result or {},
        "analysis_report": req.analysis_report or "",
        "attacker_ip": req.attacker_ip,
        "messages": [HumanMessage(content=req.message)],
    }
    response = await orchestrator.route(
        AgentRequest(agent_type=AgentType.INVESTIGATE, payload=payload)
    )
    if not response.success:
        raise HTTPException(status_code=500, detail=response.error_msg)
    structured = response.structured or {}
    return InvestigateResponse(
        session_id=req.session_id,
        stage=structured.get("current_stage", 1),
        message=response.content,
        stages_completed=structured.get("stages_completed", []),
    )
