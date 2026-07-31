"""配置中心：从 .env 读取所有配置项"""
from pydantic_settings import BaseSettings
from functools import lru_cache
from pathlib import Path


class Settings(BaseSettings):
    # ── LLM（DeepSeek / OpenAI 兼容接口）──
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model_name: str = "deepseek-chat"

    # ── Milvus 向量库（Phase 3 启用）──
    milvus_host: str = "localhost"
    milvus_port: int = 19530

    # ── Web 攻击检测 ──
    rf_model_path: str = "./outputs/rf/rf_model.pkl"
    bert_model_dir: str = "./outputs/bert/best_model"
    default_model_type: str = "rf"

    # ── 应用 ──
    app_port: int = 8000
    app_env: str = "development"
    log_level: str = "INFO"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache()
def get_settings() -> Settings:
    return Settings()
