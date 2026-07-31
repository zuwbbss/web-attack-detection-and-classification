"""LLM 工厂：统一大模型调用入口"""
from typing import Type, Any
import httpx
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from agent_core.config import get_settings
from agent_core.logger import get_logger

logger = get_logger(__name__)

_HTTP_CLIENT = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(120.0, connect=15.0))

_AGENT_MODEL_ROUTING: dict[str, str] = {
    "detection": "deepseek-chat",
    "analyze": "deepseek-chat",
    "threat_intel": "deepseek-chat",
    "report": "deepseek-chat",
    "investigate": "deepseek-chat",
    "intent": "deepseek-chat",
}

_MODEL_ID_MAP: dict[str, str] = {
    "deepseek-chat": "deepseek-chat",
}


class LLMFactory:
    _instances: dict[str, BaseChatModel] = {}

    @classmethod
    def get_llm(cls, agent_type: str = "detection") -> BaseChatModel:
        if agent_type in cls._instances:
            return cls._instances[agent_type]
        settings = get_settings()
        model_key = _AGENT_MODEL_ROUTING.get(agent_type, "deepseek-chat")
        model_id = _MODEL_ID_MAP[model_key]
        llm = init_chat_model(
            model=model_id,
            model_provider="openai",
            temperature=0,
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            max_retries=0,
            http_client=_HTTP_CLIENT,
        )
        cls._instances[agent_type] = llm
        return llm

    @classmethod
    def get_structured_llm(cls, agent_type: str, schema: Type[BaseModel]):
        llm = cls.get_llm(agent_type)
        return llm.with_structured_output(schema)

    @classmethod
    def clear_cache(cls):
        cls._instances.clear()
