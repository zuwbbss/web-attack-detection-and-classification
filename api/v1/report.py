"""报告 API — Report Agent + 全链路 Pipeline"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

from agent_core.orchestrator import AgentRequest, AgentType
from api.v1.detection import DetectionRequest

router = APIRouter()


class ReportRequest(BaseModel):
    method: Optional[str] = "GET"
    url: Optional[str] = "/"
    user_agent: Optional[str] = ""
    refer: Optional[str] = ""
    body: Optional[str] = ""
    detection_result: Optional[dict] = None
    analysis_report: Optional[str] = None
    intel_summary: Optional[str] = None


@router.post("/")
async def generate_report(req: ReportRequest):
    """基于检测/分析/情报结果生成结构化报告"""
    from main import orchestrator

    response = await orchestrator.route(
        AgentRequest(
            agent_type=AgentType.REPORT,
            payload={
                "detection": req.detection_result or {},
                "analysis": {"analysis_report": req.analysis_report or ""} if req.analysis_report else {},
                "threat_intel": {"llm_summary": req.intel_summary or ""} if req.intel_summary else {},
                "request_data": req.model_dump(exclude={"detection_result", "analysis_report", "intel_summary"}),
            },
        )
    )
    if not response.success:
        raise HTTPException(status_code=500, detail=response.error_msg)
    return {"success": True, **response.structured}


@router.post("/pipeline/full-report")
async def full_report(req: DetectionRequest):
    """全链路串联：检测 → 分析 → 情报 → 报告

    注意：由于各 Agent 的 payload 结构不同（Detection 输出扁平字段、
    Analyze 期望嵌套 detection_result），此处使用手动链式调用而非
    Orchestrator.pipeline，保证数据在各 Agent 间正确流转。
    """
    from main import orchestrator

    request_data = req.model_dump()

    # Step 1: 检测
    detect_resp = await orchestrator.route(
        AgentRequest(agent_type=AgentType.DETECTION, payload=request_data)
    )
    if not detect_resp.success:
        raise HTTPException(status_code=500, detail=f"检测失败: {detect_resp.error_msg}")
    detection_result = detect_resp.structured or {}

    # Step 2: 深度分析
    analyze_resp = await orchestrator.route(
        AgentRequest(
            agent_type=AgentType.ANALYZE,
            payload={"detection_result": detection_result, "request_data": request_data},
        )
    )
    analysis = analyze_resp.structured or {}

    # Step 3: 威胁情报
    intel_resp = await orchestrator.route(
        AgentRequest(
            agent_type=AgentType.THREAT_INTEL,
            payload={
                "query": detection_result.get("pred_name", ""),
                "detection_result": detection_result,
            },
        )
    )
    intel = intel_resp.structured or {}

    # Step 4: 报告
    report_resp = await orchestrator.route(
        AgentRequest(
            agent_type=AgentType.REPORT,
            payload={
                "detection": detection_result,
                "analysis": analysis,
                "threat_intel": intel,
                "request_data": request_data,
            },
        )
    )
    if not report_resp.success:
        raise HTTPException(status_code=500, detail=report_resp.error_msg)

    return {
        "success": True,
        "report": report_resp.content,
        "data": {
            "detection": detection_result,
            "analysis": analysis,
            "threat_intel": intel,
            "report_json": (report_resp.structured or {}).get("report_json", {}),
        },
    }
