"""Security Agent API 入口 — 与现有 Streamlit app.py 共存"""
import os
import sys
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent_core.config import get_settings
from agent_core.logger import configure_logging, get_logger
from agent_core.orchestrator import Orchestrator, AgentType
from api.router import api_router
from agents.detection import invoke_detection
from agents.analyze import invoke_analyze
from agents.threat_intel import invoke_threat_intel
from agents.report import invoke_report
from agents.investigate import invoke_investigate

settings = get_settings()

# 全局编排器
orchestrator = Orchestrator()


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(settings.log_level)
    logger = get_logger(__name__)
    # 注册 Agent
    orchestrator.register_agent(AgentType.DETECTION.value, invoke_detection)
    orchestrator.register_agent(AgentType.ANALYZE.value, invoke_analyze)
    orchestrator.register_agent(AgentType.THREAT_INTEL.value, invoke_threat_intel)
    orchestrator.register_agent(AgentType.REPORT.value, invoke_report)
    orchestrator.register_agent(AgentType.INVESTIGATE.value, invoke_investigate)
    logger.info("app.starting", env=settings.app_env, agents=["detection", "analyze", "threat_intel", "report", "investigate"])
    yield
    logger.info("app.shutting_down")


app = FastAPI(title="Security Agent API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api/v1")


@app.get("/health")
async def health():
    return {"status": "ok", "version": "2.0.0", "env": settings.app_env}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=settings.app_port, reload=True)
