"""编排层：意图路由 + 单 Agent / 串联 Pipeline"""
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field
from agent_core.logger import get_logger

logger = get_logger(__name__)


class AgentType(str, Enum):
    DETECTION = "detection"
    ANALYZE = "analyze"
    THREAT_INTEL = "threat_intel"
    REPORT = "report"
    INVESTIGATE = "investigate"


class ExecutionMode(str, Enum):
    SINGLE = "single"
    PIPELINE = "pipeline"


class AgentRequest(BaseModel):
    request_id: str = Field(default="", description="请求 ID")
    agent_type: AgentType = Field(..., description="目标 Agent")
    payload: dict = Field(default_factory=dict, description="请求数据")
    pipeline_mode: bool = Field(default=False, description="是否走串联 Pipeline")


class AgentResponse(BaseModel):
    success: bool = Field(default=True)
    agent_type: AgentType = Field(...)
    content: str = Field(default="")
    structured: Optional[dict] = Field(default=None)
    fallback_used: bool = Field(default=False)
    error_msg: Optional[str] = Field(default=None)
    metadata: dict = Field(default_factory=dict)


class PipelineResult(BaseModel):
    steps: list[AgentResponse] = Field(default_factory=list)
    combined: dict = Field(default_factory=dict)


class Orchestrator:
    """Agent 编排服务"""

    def __init__(self):
        self._agents: dict[str, Any] = {}

    def register_agent(self, agent_type: str, invoke_fn):
        self._agents[agent_type] = invoke_fn

    async def route(self, request: AgentRequest) -> AgentResponse:
        agent_type = request.agent_type.value
        invoke_fn = self._agents.get(agent_type)
        if not invoke_fn:
            return AgentResponse(
                success=False, agent_type=request.agent_type,
                error_msg=f"Unknown agent: {agent_type}"
            )
        try:
            result = await invoke_fn(request.payload)
            return AgentResponse(
                success=True, agent_type=request.agent_type,
                content=result.get("content", ""),
                structured=result.get("structured_output"),
                fallback_used=result.get("fallback_used", False),
                metadata=result.get("metadata", {}),
            )
        except Exception as e:
            logger.error("orchestrator.route_error", agent=agent_type, error=str(e))
            return AgentResponse(
                success=False, agent_type=request.agent_type, error_msg=str(e)
            )

    async def pipeline(self, request: AgentRequest, chain: list[AgentType]) -> PipelineResult:
        steps = []
        context = request.payload.copy()
        for agent_type in chain:
            step_request = AgentRequest(
                request_id=request.request_id,
                agent_type=agent_type,
                payload=context,
            )
            response = await self.route(step_request)
            steps.append(response)
            if not response.success:
                break
            if response.structured:
                context.update(response.structured)
        combined = {}
        for step in steps:
            if step.structured:
                combined.update(step.structured)
        return PipelineResult(steps=steps, combined=combined)
