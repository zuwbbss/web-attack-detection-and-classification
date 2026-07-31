"""API 路由聚合"""
from fastapi import APIRouter
from api.v1 import detection

api_router = APIRouter()
api_router.include_router(detection.router, prefix="/detection", tags=["攻击检测"])
