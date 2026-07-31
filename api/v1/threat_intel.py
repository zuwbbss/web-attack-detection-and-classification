"""威胁情报 API — Threat Intel Agent"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

router = APIRouter()


class IntelRequest(BaseModel):
    query: str = ""
    attack_type: Optional[str] = None


@router.post("/search")
async def intel_search(req: IntelRequest):
    """向量检索威胁情报"""
    from knowledge_base.vector_store import search
    results = search(req.query, top_k=5, attack_type=req.attack_type)
    return {"success": True, "results": results}


@router.post("/analyze")
async def intel_analyze(req: IntelRequest):
    """检索并生成 LLM 情报分析"""
    from main import orchestrator
    from agent_core.orchestrator import AgentRequest, AgentType
    response = await orchestrator.route(
        AgentRequest(agent_type=AgentType.THREAT_INTEL, payload=req.model_dump())
    )
    if not response.success:
        raise HTTPException(status_code=500, detail=response.error_msg)
    return {"success": True, **response.structured}
