"""API 路由聚合"""
from fastapi import APIRouter
from api.v1 import detection, analyze, threat_intel, report, investigate

api_router = APIRouter()
api_router.include_router(detection.router, prefix="/detection", tags=["攻击检测"])
api_router.include_router(analyze.router, prefix="/analyze", tags=["攻击分析"])
api_router.include_router(threat_intel.router, prefix="/threat-intel", tags=["威胁情报"])
api_router.include_router(report.router, prefix="/report", tags=["安全报告"])
api_router.include_router(investigate.router, prefix="/investigate", tags=["攻击溯源"])
