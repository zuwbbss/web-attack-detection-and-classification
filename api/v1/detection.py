"""检测 API — Detection Agent"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

from agent_core.orchestrator import AgentRequest, AgentType

router = APIRouter()


class DetectionRequest(BaseModel):
    method: Optional[str] = "GET"
    url: Optional[str] = "/"
    user_agent: Optional[str] = ""
    refer: Optional[str] = ""
    body: Optional[str] = ""
    text: Optional[str] = None
    model_type: Optional[str] = "ensemble"


class DetectionResponse(BaseModel):
    success: bool
    pred_label: Optional[int] = None
    pred_name: Optional[str] = None
    confidence: Optional[float] = None
    class_probabilities: list = []
    signals: dict = {}
    rule_adjusted: bool = False
    text: str = ""
    content: str = ""
    error_msg: Optional[str] = None


@router.post("/", response_model=DetectionResponse)
async def detect(req: DetectionRequest):
    """执行攻击检测（支持单模型和 Ensemble 融合）"""
    from main import orchestrator as global_orch
    request = AgentRequest(
        agent_type=AgentType.DETECTION,
        payload=req.model_dump(),
    )
    response = await global_orch.route(request)
    if not response.success:
        raise HTTPException(status_code=500, detail=response.error_msg)
    return DetectionResponse(
        success=True,
        content=response.content,
        **(response.structured or {}),
    )


@router.post("/rf")
async def detect_rf(req: DetectionRequest):
    """仅使用 RF 模型检测"""
    from predict_fun import predict
    result = predict({**req.model_dump(), "model_type": "rf"})
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return {"success": True, **result}


@router.post("/bert")
async def detect_bert(req: DetectionRequest):
    """仅使用 BERT 模型检测"""
    from predict_fun import predict
    result = predict({**req.model_dump(), "model_type": "bert"})
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return {"success": True, **result}
