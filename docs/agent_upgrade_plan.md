# Web 攻击检测系统 · Agent 化升级方案

> 基于 EduAgent 教育多智能体架构，为现有 Web 攻击检测系统注入 Agent 能力。
>
> 当前版本：v1.0 — 传统 ML 分类系统（RF + BERT）
> 目标版本：v2.0 — AI Agent 驱动的安全分析平台（检测 + 解释 + 情报 + 报告 + 溯源）

---

## 目录

- [一、总体架构](#一总体架构)
- [二、升级路线总览](#二升级路线总览)
- [三、Phase 0：基础设施与项目骨架](#三phase-0基础设施与项目骨架)
- [四、Phase 1：Detection Agent — 多模型集成检测](#四phase-1detection-agent--多模型集成检测)
- [五、Phase 2：Analyze Agent — LLM 攻击深度分析](#五phase-2analyze-agent--llm-攻击深度分析)
- [六、Phase 3：Threat Intel Agent — 威胁情报 RAG](#六phase-3threat-intel-agent--威胁情报-rag)
- [七、Phase 4：Report Agent — 安全报告生成](#七phase-4report-agent--安全报告生成)
- [八、Phase 5：Investigate Agent — 交互式攻击溯源](#八phase-5investigate-agent--交互式攻击溯源)
- [九、验证与测试](#九验证与测试)
- [十、附录](#十附录)

---

## 一、总体架构

### 1.1 最终目标架构

```
┌──────────────────────────────────────────────────────────────────┐
│                         Frontend (Streamlit)                      │
│  ┌─────────┐ ┌──────────┐ ┌──────────┐ ┌───────────┐ ┌────────┐ │
│  │检测面板   │ │分析面板   │ │情报面板   │ │报告面板    │ │溯源对话 │ │
│  └────┬────┘ └────┬─────┘ └────┬─────┘ └─────┬─────┘ └───┬────┘ │
└───────┼───────────┼────────────┼──────────────┼───────────┼──────┘
        │           │            │              │           │
┌───────┴───────────┴────────────┴──────────────┴───────────┴──────┐
│                      API Layer (FastAPI)                          │
│  /api/v1/detect  /api/v1/analyze  /api/v1/intel  /api/v1/report  │
│                    /api/v1/investigate                             │
└───────┬───────────┬────────────┬──────────────┬───────────┬──────┘
        │           │            │              │           │
┌───────┴───────────┴────────────┴──────────────┴───────────┴──────┐
│                    Orchestrator 编排层                             │
│              意图路由 / 模型融合 / 多 Agent 串联 Pipeline          │
└───┬───────────┬───────────┬───────────┬───────────┬──────────┬───┘
    │           │           │           │           │          │
┌───┴───┐ ┌────┴────┐ ┌───┴────┐ ┌───┴────┐ ┌────┴─────┐ ┌──┴───┐
│Detect │ │ Analyze │ │ Threat │ │ Report │ │Investigate│ │Memory│
│Agent  │ │  Agent  │ │Intel   │ │ Agent  │ │  Agent    │ │Module│
│多模型  │ │ LLM 解释 │ │ RAG    │ │结构化   │ │ 状态机    │ │攻击者 │
│融合    │ │         │ │检索    │ │报告     │ │ 对话      │ │画像   │
└───┬───┘ └────┬────┘ └───┬────┘ └───┬────┘ └────┬─────┘ └──┬───┘
    │           │           │           │           │          │
┌───┴───────────────────┐ ┌─┴────────┐ ┌──────────┴───────┐  │
│  RF Model  │  BERT    │ │ Milvus  │ │  DeepSeek LLM   │  │
│  (Pipeline)│ (BertFor │ │ 向量库   │ │  (自研/第三方)   │  │
│            │ Sequence)│ │ CVE/攻防 │ │                 │  │
└────────────┴──────────┘ └──────────┘ └─────────────────┘  │
```

### 1.2 项目目录结构（最终态）

```
Web_Attack_Detection_and_Classification/
├── agent_core/                  # ★ 新增：Agent 核心基础设施
│   ├── __init__.py
│   ├── orchestrator.py          # 编排层
│   ├── llm_factory.py           # LLM 工厂
│   ├── logger.py                # 结构化日志
│   ├── retry.py                 # 重试降级
│   ├── exceptions.py            # 异常体系
│   ├── memory.py                # 攻击者画像记忆
│   └── config.py                # 配置中心
│
├── agents/                      # ★ 新增：五个 Agent
│   ├── __init__.py
│   ├── detection/               # Phase 1
│   │   ├── __init__.py
│   │   ├── graph.py
│   │   ├── nodes.py
│   │   ├── state.py
│   │   └── prompts.py
│   ├── analyze/                 # Phase 2
│   │   ├── __init__.py
│   │   ├── graph.py
│   │   ├── nodes.py
│   │   ├── state.py
│   │   └── prompts.py
│   ├── threat_intel/            # Phase 3
│   │   ├── __init__.py
│   │   ├── graph.py
│   │   ├── nodes.py
│   │   ├── state.py
│   │   └── prompts.py
│   ├── report/                  # Phase 4
│   │   ├── __init__.py
│   │   ├── graph.py
│   │   ├── nodes.py
│   │   ├── state.py
│   │   └── prompts.py
│   └── investigate/            # Phase 5
│       ├── __init__.py
│       ├── graph.py
│       ├── nodes.py
│       ├── state.py
│       └── prompts.py
│
├── api/                         # ★ 新增：FastAPI 接口
│   ├── __init__.py
│   ├── router.py
│   └── v1/
│       ├── __init__.py
│       ├── detection.py
│       ├── analyze.py
│       ├── threat_intel.py
│       ├── report.py
│       └── investigate.py
│
├── knowledge_base/              # ★ 新增：知识库
│   ├── __init__.py
│   ├── vector_store.py          # Milvus 向量库封装
│   ├── embedder.py              # 嵌入模型封装
│   └── data/                    # 种子数据
│       ├── cve_samples.json
│       └── attack_patterns.json
│
├── frontend/                    # ★ 新增：Vue3 前端（可选）
│   └── ...
│
├── models/                      # 已有：模型权重
│   └── bert-base-chinese/
│
├── outputs/                     # 已有：训练产出
│   ├── rf/
│   ├── bert/
│   └── data/
│
├── data/                        # 已有：原始数据
│
├── app.py                       # 已有 ✅（升级为统一入口）
├── api.py                       # 已有 ✅（保留兼容）
├── predict_fun.py               # 已有 ✅（保留兼容）
├── data_preprocess.py           # 已有 ✅
├── rf_model.py                  # 已有 ✅
├── bert_model.py                # 已有 ✅
├── evaluate.py                  # 已有 ✅
│
├── requirements-agent.txt       # ★ 新增：Agent 额外依赖
├── docker-compose.yml           # ★ 新增：Milvus + PostgreSQL
├── .env.example                 # ★ 新增：环境变量模板
│
└── docs/
    └── agent_upgrade_plan.md    # ★ 本文档
```

---

## 二、升级路线总览

| Phase | 周期 | 主题 | 产出 | 依赖 |
|:-----:|:----:|------|------|:----:|
| **P0** | 1 天 | 基础设施骨架 | agent_core/ 目录 + FastAPI 入口 | 无 |
| **P1** | 3 天 | Detection Agent | 多模型融合编排 + 检测 API | P0 |
| **P2** | 3 天 | Analyze Agent | LLM 攻击深度解释 | P1 + DeepSeek API |
| **P3** | 3 天 | Threat Intel Agent | 威胁情报 RAG 检索 | P0 + Milvus |
| **P4** | 2 天 | Report Agent | 结构化的安全报告 | P1 + P2 |
| **P5** | 3 天 | Investigate Agent | 交互式攻击溯源对话 | P1 + P2 + P4 |
| **合计** | **15天** | | | |

---

## 三、Phase 0：基础设施与项目骨架

### 目标

搭建 Agent 架构的"骨架"——所有 Agent 公用的基础设施，不涉及业务逻辑。

### 步骤

#### Step 0.1：创建 agent_core 包

新建 `agent_core/` 目录，包含 7 个公用模块（全部从 EduAgent 移植，仅做命名调整）。

##### 0.1.1 配置中心 — `agent_core/config.py`

```python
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
    milvvus_host: str = "localhost"
    milvus_port: int = 19530

    # ── Web 攻击检测 ──
    rf_model_path: str = "./outputs/rf/rf_model.pkl"
    bert_model_dir: str = "./outputs/bert/best_model"
    default_model_type: str = "rf"

    # ── 应用 ──
    app_port: int = 8000
    app_env: str = "development"
    log_level: str = "INFO"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
```

##### 0.1.2 日志系统 — `agent_core/logger.py`

```python
"""结构化日志工具"""
import logging
import sys


class _Logger:
    def __init__(self, name: str):
        self._log = logging.getLogger(name)

    def _fmt(self, event: str, **kw) -> str:
        if kw:
            return event + " | " + " ".join(f"{k}={v!r}" for k, v in kw.items())
        return event

    def info(self, event: str, **kw):
        self._log.info(self._fmt(event, **kw))

    def warning(self, event: str, **kw):
        self._log.warning(self._fmt(event, **kw))

    def error(self, event: str, **kw):
        exc_info = kw.pop("exc_info", False)
        self._log.error(self._fmt(event, **kw), exc_info=exc_info)


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
        level=getattr(logging, level.upper(), logging.INFO),
        force=True,
    )
    for lib in ("httpx", "httpcore", "sqlalchemy"):
        logging.getLogger(lib).setLevel(logging.WARNING)


def get_logger(name: str) -> _Logger:
    return _Logger(name)
```

##### 0.1.3 异常体系 — `agent_core/exceptions.py`

```python
"""统一异常体系"""
class SecurityAgentBaseError(Exception):
    def __init__(self, message: str, agent_type: str = "", details: dict = None):
        super().__init__(message)
        self.agent_type = agent_type
        self.details = details or {}


class LLMAPIError(SecurityAgentBaseError):
    """大模型 API 调用失败（可重试）"""
    pass


class ModelInferenceError(SecurityAgentBaseError):
    """模型推理失败（可重试）"""
    pass


class MilvusConnectionError(SecurityAgentBaseError):
    """向量库连接失败（可重试）"""
    pass


class InvalidInputError(SecurityAgentBaseError):
    """输入不合法（不可重试）"""
    pass


class IntentRouteError(SecurityAgentBaseError):
    """意图路由失败"""
    pass
```

##### 0.1.4 重试降级 — `agent_core/retry.py`

```python
"""三层兜底：重试 → Agent降级 → 系统保底"""
import asyncio
from functools import wraps
from typing import Callable, Any, Optional

from agent_core.exceptions import LLMAPIError, ModelInferenceError, MilvusConnectionError, InvalidInputError
from agent_core.logger import get_logger

logger = get_logger(__name__)

RETRYABLE_ERRORS = (LLMAPIError, ModelInferenceError, MilvusConnectionError, TimeoutError, ConnectionError)
NON_RETRYABLE_ERRORS = (InvalidInputError,)

MAX_RETRIES = 2
RETRY_DELAYS = [1.0, 3.0]
TIMEOUT_PER_ATTEMPT = 120.0


def with_retry(agent_type: str = ""):
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args, **kwargs) -> Any:
            last_error = None
            for attempt in range(MAX_RETRIES + 1):
                try:
                    result = await asyncio.wait_for(func(*args, **kwargs), timeout=TIMEOUT_PER_ATTEMPT)
                    if attempt > 0:
                        logger.info("retry.succeeded", agent_type=agent_type, attempt=attempt + 1)
                    return result
                except NON_RETRYABLE_ERRORS:
                    raise
                except Exception as e:
                    last_error = e
                    if attempt < MAX_RETRIES:
                        delay = RETRY_DELAYS[attempt]
                        logger.warning("retry.attempt_failed", agent_type=agent_type, attempt=attempt + 1, error=str(e))
                        await asyncio.sleep(delay)
            logger.error("retry.all_failed", agent_type=agent_type, error=str(last_error))
            return {"fallback_used": True, "content": "服务暂时不可用，请稍后重试。", "structured_output": None}
        return wrapper
    return decorator
```

##### 0.1.5 LLM 工厂 — `agent_core/llm_factory.py`

```python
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
```

##### 0.1.6 记忆模块 — `agent_core/memory.py`

```python
"""攻击者画像记忆：维护每次攻击事件的上下文"""
from typing import Optional
from agent_core.logger import get_logger

logger = get_logger(__name__)

# 攻击者画像存储 {attacker_ip: profile dict}
_attacker_profiles: dict[str, dict] = {}

# 会话记忆 {session_id: [messages]}
_session_memories: dict[str, list[dict]] = {}


def get_attacker_profile(ip_address: str) -> dict:
    """获取攻击者画像，不存在则初始化"""
    if ip_address not in _attacker_profiles:
        _attacker_profiles[ip_address] = {
            "ip": ip_address,
            "first_seen": None,
            "last_seen": None,
            "attack_count": 0,
            "attack_types": {},
            "total_requests": 0,
            "tags": [],
        }
    return _attacker_profiles[ip_address]


def update_attacker_profile(ip_address: str, attack_type: str) -> dict:
    """更新攻击者画像"""
    from datetime import datetime
    profile = get_attacker_profile(ip_address)
    now = datetime.now().isoformat()
    if profile["first_seen"] is None:
        profile["first_seen"] = now
    profile["last_seen"] = now
    profile["attack_count"] += 1
    profile["attack_types"][attack_type] = profile["attack_types"].get(attack_type, 0) + 1
    profile["total_requests"] += 1
    return profile


def add_session_message(session_id: str, role: str, content: str) -> None:
    """添加会话消息"""
    if session_id not in _session_memories:
        _session_memories[session_id] = []
    _session_memories[session_id].append({"role": role, "content": content})


def get_session_context(session_id: str, max_messages: int = 10) -> list[dict]:
    """获取最近的会话上下文"""
    memory = _session_memories.get(session_id, [])
    return memory[-max_messages:]
```

##### 0.1.7 编排层 — `agent_core/orchestrator.py`

```python
"""编排层：意图路由 + 单 Agent / 串联 Pipeline"""
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field
from agent_core.logger import get_logger
from agent_core.retry import with_retry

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
```

#### Step 0.2：创建入口目录结构

```bash
mkdir -p agents/detection agents/analyze agents/threat_intel agents/report agents/investigate
mkdir -p api/v1
mkdir -p knowledge_base/data
mkdir -p docs
```

在每个 `__init__.py` 中写入 `# Security Agent` 头注释。

#### Step 0.3：添加依赖文件

创建 `requirements-agent.txt`：

```txt
# FastAPI 框架
fastapi>=0.115.0
uvicorn[standard]>=0.30.0

# LangChain 生态（LLM 工厂）
langchain>=0.3.0
langchain-community>=0.3.0
langchain-openai>=0.2.0
langchain-core>=0.3.0

# 向量数据库（Phase 3）
pymilvus>=2.4.0

# 嵌入模型（Phase 3）
sentence-transformers>=3.0.0

# 配置
pydantic-settings>=2.5.0

# HTTP
httpx>=0.27.0

# 现有依赖保留
```

#### Step 0.4：创建 FastAPI 入口

新建 `main.py`（与现有 `app.py` Streamlit 入口共存）：

```python
"""Security Agent API 入口 — 与现有 Streamlit app.py 共存"""
import os
import sys
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent_core.config import get_settings
from agent_core.logger import configure_logging, get_logger
from api.router import api_router

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(settings.log_level)
    logger = get_logger(__name__)
    logger.info("app.starting", env=settings.app_env)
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
```

#### Step 0.5：创建 API 路由骨架

`api/router.py`：

```python
from fastapi import APIRouter
from api.v1 import detection

api_router = APIRouter()
api_router.include_router(detection.router, prefix="/detection", tags=["攻击检测"])
```

`api/v1/__init__.py` → 空文件  
`api/__init__.py` → 空文件

`api/v1/detection.py`（初始骨架）：

```python
from fastapi import APIRouter

router = APIRouter()


@router.get("/")
async def root():
    return {"message": "Detection Agent API"}
```

#### Step 0.6：创建环境变量模板

`.env.example`：

```bash
# LLM 配置
LLM_API_KEY=your_api_key_here
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_MODEL_NAME=deepseek-chat

# Milvus 配置（Phase 3）
MILVUS_HOST=localhost
MILVUS_PORT=19530

# 应用
APP_PORT=8000
APP_ENV=development
LOG_LEVEL=INFO
```

#### Step 0.7：创建 Docker Compose（Phase 3 前置）

`docker-compose.yml`：

```yaml
version: "3.9"
services:
  milvus:
    image: milvusdb/milvus:v2.4.0
    container_name: security_agent_milvus
    ports:
      - "19530:19530"
    environment:
      ETCD_USE_EMBED: "true"
      ETCD_DATA_DIR: /var/lib/milvus/etcd
    volumes:
      - milvus_data:/var/lib/milvus

volumes:
  milvus_data:
```

#### Step 0.8：验证 Phase 0

```bash
cd Web_Attack_Detection_and_Classification

# 1. 确认目录结构
ls -la agent_core/ agents/ api/ main.py

# 2. 安装依赖
pip install -r requirements-agent.txt

# 3. 验证导入
python -c "from agent_core.config import get_settings; print(get_settings().llm_model_name)"

# 4. 启动 FastAPI
python -m uvicorn main:app --reload

# 5. 测试健康检查
curl http://localhost:8000/health
# 预期: {"status":"ok","version":"2.0.0","env":"development"}
```

### ✅ Phase 0 完成标志

- [ ] `agent_core/` 7 个模块均可导入
- [ ] `main.py` 可启动，`/health` 正常返回
- [ ] `docker-compose.yml` 可启动 Milvus

---

## 四、Phase 1：Detection Agent — 多模型集成检测

### 目标

用 Agent 架构包裹现有 RF 和 BERT 模型，加入 Orchestrator 编排，实现多模型融合预测。

### 架构

```
                      DetectionAgent
┌──────────────────────────────────────────────────────────┐
│                                                          │
│  输入 HTTP 请求                                            │
│      │                                                    │
│      ▼                                                    │
│  ┌──────────────┐     ┌──────────────┐                    │
│  │  RF Predict  │     │ BERT Predict │  ← 并行执行        │
│  │  (复用已有)   │     │  (复用已有)   │                    │
│  └──────┬───────┘     └──────┬───────┘                    │
│         │                   │                            │
│         ▼                   ▼                            │
│  ┌────────────────────────────────────┐                  │
│  │        Ensemble Merger             │  ← 加权融合       │
│  │  (Orchestrator 内的融合策略)        │                  │
│  └────────────────────────────────────┘                  │
│         │                                                │
│         ▼                                                │
│  ┌────────────────────────────────────┐                  │
│  │        Rule Adjuster               │  ← 复用现有规则   │
│  │  (apply_rule_based_adjustment)     │                  │
│  └────────────────────────────────────┘                  │
│         │                                                │
│         ▼                                                │
│    返回：类型 + 置信度 + 概率分布 + 特征信号                │
└──────────────────────────────────────────────────────────┘
```

### 步骤

#### Step 1.1：创建 Detection Agent 状态定义

`agents/detection/state.py`：

```python
"""Detection Agent 状态定义"""
from typing import Annotated, Optional
from typing_extensions import TypedDict


class DetectionState(TypedDict):
    """检测 Agent 的状态"""

    # ── 输入 ──
    raw_request: dict                  # 原始 HTTP 请求字段
    model_type: str                    # "rf" / "bert" / "ensemble"

    # ── 特征工程中间结果 ──
    request_data: dict                 # 标准化后的请求数据
    text: str                          # 统一文本格式
    signals: dict                      # 规则信号（SQLi/XSS/RCE 等标记）

    # ── 各模型结果 ──
    rf_result: Optional[dict]          # RF 预测结果
    bert_result: Optional[dict]        # BERT 预测结果

    # ── 融合结果 ──
    ensemble_result: Optional[dict]    # 融合后的最终结果
    pred_label: Optional[int]          # 最终预测标签编号
    pred_name: Optional[str]           # 最终预测标签名
    confidence: Optional[float]        # 置信度
    class_probabilities: list          # 各类概率分布
    rule_adjusted: bool                # 是否经规则调整

    # ── 控制标记 ──
    fallback_used: bool                # 是否触发降级
    error_msg: Optional[str]           # 错误信息
```

#### Step 1.2：创建 Detection Agent 节点

`agents/detection/nodes.py`：

```python
"""Detection Agent 节点函数"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from agent_core.logger import get_logger
from agents.detection.state import DetectionState

# 复用现有模块
from predict_fun import (
    build_text_from_payload, extract_request_signals,
    predict_with_rf, predict_with_bert,
    apply_rule_based_adjustment, load_label_config, resolve_model_type,
)

logger = get_logger(__name__)


async def extract_features_node(state: DetectionState) -> dict:
    """Step 1：特征提取 — 将 HTTP 请求转为统一文本 + 信号标记"""
    payload = state.get("raw_request", {})
    text, request_data = build_text_from_payload(payload)
    signals = extract_request_signals(request_data)
    logger.info("detection.features_extracted", text_len=len(text))
    return {
        "text": text,
        "request_data": request_data,
        "signals": signals,
    }


async def rf_predict_node(state: DetectionState) -> dict:
    """Step 2a：RF 模型预测"""
    try:
        text = state.get("text", "")
        label_config = load_label_config()
        result = predict_with_rf(text, label_config)
        logger.info("detection.rf_predicted", label=result["pred_name"], conf=result.get("confidence"))
        return {"rf_result": result}
    except Exception as e:
        logger.error("detection.rf_error", error=str(e))
        return {"rf_result": None, "error_msg": str(e)}


async def bert_predict_node(state: DetectionState) -> dict:
    """Step 2b：BERT 模型预测"""
    try:
        text = state.get("text", "")
        label_config = load_label_config()
        result = predict_with_bert(text, label_config)
        logger.info("detection.bert_predicted", label=result["pred_name"], conf=result.get("confidence"))
        return {"bert_result": result}
    except Exception as e:
        logger.error("detection.bert_error", error=str(e))
        return {"bert_result": None, "error_msg": str(e)}


async def ensemble_node(state: DetectionState) -> dict:
    """Step 3：多模型融合 — 加权投票"""
    rf_result = state.get("rf_result")
    bert_result = state.get("bert_result")

    if rf_result and bert_result:
        # 加权平均（RF 权重 0.4，BERT 权重 0.6）
        rf_probs = {item["name"]: item["probability"] for item in rf_result.get("class_probabilities", [])}
        bert_probs = {item["name"]: item["probability"] for item in bert_result.get("class_probabilities", [])}
        all_classes = set(list(rf_probs.keys()) + list(bert_probs.keys()))
        ensemble_probs = {}
        for cls in all_classes:
            rf_p = rf_probs.get(cls, 0.0) * 0.4
            bert_p = bert_probs.get(cls, 0.0) * 0.6
            ensemble_probs[cls] = rf_p + bert_p

        # 归一化
        total = sum(ensemble_probs.values())
        normalized = {k: v / total for k, v in ensemble_probs.items()}
        top_class = max(normalized, key=normalized.get)
        label_config = load_label_config()
        label_map = {name: int(label) for label, name in label_config.items()}

        ensemble_result = {
            "pred_label": label_map.get(top_class, -1),
            "pred_name": top_class,
            "confidence": normalized[top_class],
            "class_probabilities": [
                {"label": label_map.get(name, -1), "name": name, "probability": round(prob, 6)}
                for name, prob in sorted(normalized.items(), key=lambda x: -x[1])
            ],
        }
    else:
        # 单一模型兜底
        fallback = rf_result or bert_result
        if not fallback:
            return {"error_msg": "所有模型均不可用", "fallback_used": True}
        ensemble_result = dict(fallback)
        ensemble_result["fallback_used"] = True

    rule_adjusted_result = apply_rule_based_adjustment(ensemble_result, state.get("request_data", {}))

    return {
        "ensemble_result": rule_adjusted_result,
        "pred_label": rule_adjusted_result.get("pred_label"),
        "pred_name": rule_adjusted_result.get("pred_name"),
        "confidence": rule_adjusted_result.get("confidence"),
        "class_probabilities": rule_adjusted_result.get("class_probabilities", []),
        "rule_adjusted": rule_adjusted_result.get("rule_adjusted", False),
    }
```

#### Step 1.3：创建 Detection Agent 图

`agents/detection/graph.py`：

```python
"""Detection Agent — LangGraph 状态图"""
from langgraph.graph import StateGraph, START, END
from agents.detection.state import DetectionState
from agents.detection.nodes import (
    extract_features_node, rf_predict_node, bert_predict_node, ensemble_node,
)


def build_detection_graph():
    builder = StateGraph(DetectionState)

    builder.add_node("extract_features", extract_features_node)
    builder.add_node("rf_predict", rf_predict_node)
    builder.add_node("bert_predict", bert_predict_node)
    builder.add_node("ensemble", ensemble_node)

    builder.add_edge(START, "extract_features")
    # extract → rf 和 bert 并行
    builder.add_edge("extract_features", "rf_predict")
    builder.add_edge("extract_features", "bert_predict")
    # rf + bert → ensemble
    builder.add_edge("rf_predict", "ensemble")
    builder.add_edge("bert_predict", "ensemble")
    builder.add_edge("ensemble", END)

    return builder.compile()
```

#### Step 1.4：创建 Detection Agent 入口

`agents/detection/__init__.py`：

```python
from agents.detection.graph import build_detection_graph

_detection_graph = None


def get_detection_graph():
    global _detection_graph
    if _detection_graph is None:
        _detection_graph = build_detection_graph()
    return _detection_graph


async def invoke_detection(payload: dict) -> dict:
    """Detection Agent 调用入口（供 Orchestrator 使用）"""
    graph = get_detection_graph()
    state = {"raw_request": payload, "model_type": payload.get("model_type", "ensemble"),
             "class_probabilities": [], "fallback_used": False, "rule_adjusted": False}
    result = await graph.ainvoke(state)
    return {
        "content": f"检测完成：{result.get('pred_name', 'unknown')}（置信度：{result.get('confidence', 0):.2%}）",
        "structured_output": {
            "pred_label": result.get("pred_label"),
            "pred_name": result.get("pred_name"),
            "confidence": result.get("confidence"),
            "class_probabilities": result.get("class_probabilities", []),
            "signals": result.get("signals", {}),
            "text": result.get("text", ""),
            "request_data": result.get("request_data", {}),
            "rule_adjusted": result.get("rule_adjusted", False),
            "fallback_used": result.get("fallback_used", False),
        },
        "metadata": {"model_type": "ensemble"},
    }
```

#### Step 1.5：注册到 Orchestrator

更新 `agent_core/orchestrator.py` 的 `setup` 函数，或在 `main.py` 中注册：

```python
# 在 main.py lifespan 阶段
from agents.detection import invoke_detection
from agent_core.orchestrator import Orchestrator, AgentType

orchestrator = Orchestrator()

@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(settings.log_level)
    logger = get_logger(__name__)
    # 注册 Agent
    orchestrator.register_agent(AgentType.DETECTION.value, invoke_detection)
    logger.info("app.started")
    yield
    logger.info("app.shutting_down")
```

#### Step 1.6：更新 API 路由

`api/v1/detection.py`：

```python
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

from agent_core.orchestrator import Orchestrator, AgentRequest, AgentType

router = APIRouter()
orchestrator = Orchestrator()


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
    # 从全局的 orchestrator 获取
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
```

#### Step 1.7：更新 app.py 增加 Ensemble 选项

在 `app.py` 中修改原有 `selectbox` 的选项，增加 `"ensemble"`：

```python
# 原代码
model_type = st.selectbox("选择模型", ["rf", "bert"])

# 改为
model_type = st.selectbox("选择模型", ["rf", "bert", "ensemble"],
                          format_func=lambda x: {"rf": "RF", "bert": "BERT", "ensemble": "RF+BERT 融合"}.get(x, x.upper()))
```

### ✅ Phase 1 完成标志

- [ ] `POST /api/v1/detection/` 返回 Ensemble 融合结果
- [ ] `POST /api/v1/detection/rf` 兼容旧版 RF 结果
- [ ] `POST /api/v1/detection/bert` 兼容旧版 BERT 结果
- [ ] 返回结果中多了 `signals` 和 `rule_adjusted` 字段
- [ ] Streamlit app.py 可选 ensemble 模式

---

## 五、Phase 2：Analyze Agent — LLM 攻击深度分析

### 目标

在检测结果之上，用 LLM 对攻击做深度分析，输出攻击原理解释、payload 解析、修复建议。

### 步骤

#### Step 2.1：创建 Prompts

`agents/analyze/prompts.py`：

```python
SYSTEM_PROMPT = """你是一个 Web 安全分析专家。你的任务是对 HTTP 请求攻击检测结果进行深度分析。

【你的能力】
- 解析攻击 Payload 的原理和技术细节
- 定位请求中具体的恶意参数和攻击向量
- 给出针对性的修复建议
- 使用严谨、专业的中文输出"""

ANALYSIS_PROMPT = """分析以下 HTTP 请求的攻击特征：

【请求信息】
请求方法：{method}
URL：{url}
User-Agent：{user_agent}
请求体：{body}

【检测结果】
攻击类型：{attack_type}
置信度：{confidence:.2%}

【检测到的攻击信号】
{signal_details}

【类别概率分布】
{prob_distribution}

请按以下结构输出分析报告：

## 攻击类型与判定依据
- 判断为该类型的依据是什么
- 置信度分析与合理性评估

## Payload 解析
- 精确定位请求中的恶意部分
- 解码/解释 payload 的真实意图
- 分析其攻击向量

## 受影响参数
- 列出所有受影响的请求参数
- 说明每个参数存在的风险

## 可能的攻击意图
- 攻击者可能想达成什么目的
- 后续可能的攻击步骤

## 修复建议
- 针对当前攻击的具体防御措施
- 代码层/配置层/WAF 层的建议
"""

REPAIR_ADVICE_PROMPT = """基于以下攻击场景，生成具体的代码级修复建议：

攻击类型：{attack_type}
受影响参数：{params}
攻击原理：{principle}

请提供：
1. 有漏洞的代码示例和修复后的代码示例
2. WAF 规则建议
3. 安全配置检查清单"""
```

#### Step 2.2：创建 Analyze Agent

`agents/analyze/state.py`：

```python
from typing import Optional
from typing_extensions import TypedDict


class AnalyzeState(TypedDict):
    detection_result: dict            # Detection Agent 的输出
    request_data: dict                # HTTP 请求数据

    analysis_report: Optional[str]    # LLM 生成的分析报告
    repair_advice: Optional[str]      # LLM 生成的修复建议
    key_findings: list                # 关键发现摘要

    error_msg: Optional[str]
```

`agents/analyze/prompts.py`：（上面已包含）

`agents/analyze/nodes.py`：

```python
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from agent_core.logger import get_logger
from agent_core.llm_factory import LLMFactory
from agents.analyze.prompts import SYSTEM_PROMPT, ANALYSIS_PROMPT
from langchain_core.messages import SystemMessage, HumanMessage

logger = get_logger(__name__)


async def analyze_node(state: dict) -> dict:
    """LLM 分析攻击结果"""
    detection = state.get("detection_result", {})
    request_data = state.get("request_data", {})
    signals = detection.get("signals", {})

    # 格式化信号
    signal_lines = []
    for key, val in signals.items():
        if isinstance(val, bool) and val:
            signal_lines.append(f"- {key}: 检测到")
    signal_details = "\n".join(signal_lines) if signal_lines else "- 未检测到明显攻击特征"

    # 格式化概率分布
    probs = detection.get("class_probabilities", [])
    prob_lines = [f"- {p['name']}: {p['probability']:.2%}" for p in probs[:5]]
    prob_dist = "\n".join(prob_lines)

    prompt = ANALYSIS_PROMPT.format(
        method=request_data.get("method", ""),
        url=request_data.get("url", ""),
        user_agent=request_data.get("user_agent", ""),
        body=request_data.get("body", ""),
        attack_type=detection.get("pred_name", "unknown"),
        confidence=detection.get("confidence", 0),
        signal_details=signal_details,
        prob_distribution=prob_dist,
    )

    llm = LLMFactory.get_llm("analyze")
    response = await llm.ainvoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ])

    report = response.content if hasattr(response, "content") else str(response)
    logger.info("analyze.completed", report_len=len(report))

    return {
        "analysis_report": report,
        "key_findings": _extract_findings(report),
    }


def _extract_findings(report: str) -> list:
    """从报告中提取关键发现"""
    findings = []
    sections = report.split("## ")
    for section in sections:
        if section.strip():
            title = section.split("\n")[0].strip()
            findings.append(title)
    return findings
```

`agents/analyze/graph.py`：

```python
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict


class AnalyzeState(TypedDict):
    detection_result: dict
    request_data: dict
    analysis_report: str
    repair_advice: str
    key_findings: list
    error_msg: str


def build_analyze_graph():
    from agents.analyze.nodes import analyze_node

    builder = StateGraph(AnalyzeState)
    builder.add_node("analyze", analyze_node)
    builder.add_edge(START, "analyze")
    builder.add_edge("analyze", END)
    return builder.compile()
```

#### Step 2.3：Analyze Agent 入口 + API

`agents/analyze/__init__.py`：

```python
from agents.analyze.graph import build_analyze_graph

_analyze_graph = None


def get_analyze_graph():
    global _analyze_graph
    if _analyze_graph is None:
        _analyze_graph = build_analyze_graph()
    return _analyze_graph


async def invoke_analyze(payload: dict) -> dict:
    graph = get_analyze_graph()
    result = await graph.ainvoke(payload)
    return {
        "content": result.get("analysis_report", ""),
        "structured_output": {
            "analysis_report": result.get("analysis_report", ""),
            "key_findings": result.get("key_findings", []),
        },
        "metadata": {"agent": "analyze"},
    }
```

`api/v1/analyze.py`：

```python
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

router = APIRouter()


class AnalyzeRequest(BaseModel):
    method: Optional[str] = "GET"
    url: Optional[str] = "/"
    user_agent: Optional[str] = ""
    refer: Optional[str] = ""
    body: Optional[str] = ""
    detection_result: Optional[dict] = None


@router.post("/")
async def analyze(req: AnalyzeRequest):
    from main import orchestrator
    from agent_core.orchestrator import AgentRequest, AgentType

    # 如果没传 detection_result，先自动检测
    detection_result = req.detection_result
    if not detection_result:
        detect_req = AgentRequest(agent_type=AgentType.DETECTION, payload=req.model_dump(exclude={"detection_result"}))
        detect_resp = await orchestrator.route(detect_req)
        if not detect_resp.success:
            raise HTTPException(status_code=500, detail="检测失败")
        detection_result = detect_resp.structured or {}

    analyze_req = AgentRequest(
        agent_type=AgentType.ANALYZE,
        payload={"detection_result": detection_result, "request_data": req.model_dump(exclude={"detection_result"})},
    )
    response = await orchestrator.route(analyze_req)
    if not response.success:
        raise HTTPException(status_code=500, detail=response.error_msg)
    return {
        "success": True,
        "analysis_report": response.content,
        "key_findings": (response.structured or {}).get("key_findings", []),
    }
```

#### Step 2.4：注册到 Orchestrator + Router

在 `main.py` 中追加：

```python
from agents.analyze import invoke_analyze
orchestrator.register_agent(AgentType.ANALYZE.value, invoke_analyze)
```

在 `api/router.py` 中追加：

```python
from api.v1 import analyze
api_router.include_router(analyze.router, prefix="/analyze", tags=["攻击分析"])
```

### ✅ Phase 2 完成标志

- [ ] `POST /api/v1/analyze/` 返回 LLM 生成的攻击分析报告
- [ ] 报告中包含攻击原理、Payload 解析、修复建议
- [ ] 可独立调用，也可内置调用 Detection Agent 后再分析

---

## 六、Phase 3：Threat Intel Agent — 威胁情报 RAG

### 目标

搭建威胁情报向量知识库，让 Agent 能检索历史 CVE、攻击模式、安全公告，为检测和分析提供情报上下文。

### 步骤

#### Step 3.1：准备种子知识数据

`knowledge_base/data/cve_samples.json`：

```json
[
  {
    "id": "CVE-2024-1234",
    "type": "sql_injection",
    "title": "某 CMS 系统 SQL 注入漏洞",
    "description": "... 通过 url 参数传入恶意 SQL 语句 ...",
    "payload_example": "?id=1' AND SLEEP(5)--",
    "affected_software": "CMS v2.1",
    "mitigation": "使用参数化查询"
  },
  {
    "id": "CVE-2024-5678",
    "type": "xss",
    "title": "某电商平台存储型 XSS",
    "description": "...",
    "payload_example": "<script>alert('XSS')</script>",
    "affected_software": "Shop v3.0",
    "mitigation": "输出 HTML 转义"
  }
]
```

`knowledge_base/data/attack_patterns.json`：

```json
[
  {
    "pattern_id": "SQLI-001",
    "type": "sql_injection",
    "name": "布尔盲注",
    "description": "...",
    "indicators": ["' and 1=1--", "' or '1'='1"],
    "detection_tips": "关注参数中 and/or 后跟比较表达式"
  }
]
```

#### Step 3.2：知识库向量化模块

`knowledge_base/__init__.py` → 空文件

`knowledge_base/embedder.py`：

```python
"""嵌入模型封装"""
from sentence_transformers import SentenceTransformer
from functools import lru_cache


@lru_cache(maxsize=1)
def get_embedder(model_name: str = "BAAI/bge-small-zh-v1.5"):
    return SentenceTransformer(model_name)


def embed_text(text: str) -> list[float]:
    return get_embedder().encode(text).tolist()
```

`knowledge_base/vector_store.py`：

```python
"""Milvus 向量库封装"""
import json
from pathlib import Path
from typing import Optional
from pymilvus import connections, Collection, CollectionSchema, FieldSchema, DataType, utility
from agent_core.config import get_settings
from agent_core.logger import get_logger
from knowledge_base.embedder import embed_text

logger = get_logger(__name__)

COLLECTION_NAME = "threat_intel"
DIMENSION = 512  # bge-small-zh 的维度


def _connect():
    settings = get_settings()
    connections.connect(host=settings.milvus_host, port=settings.milvus_port)


def init_collection():
    """初始化威胁情报集合"""
    _connect()
    if utility.has_collection(COLLECTION_NAME):
        collection = Collection(COLLECTION_NAME)
        collection.load()
        return collection

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="source_id", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="type", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=8192),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=DIMENSION),
    ]
    schema = CollectionSchema(fields, description="威胁情报知识库")
    collection = Collection(COLLECTION_NAME, schema)
    index_params = {"index_type": "IVF_FLAT", "metric_type": "IP", "params": {"nlist": 128}}
    collection.create_index("embedding", index_params)
    collection.load()
    return collection


def seed_from_jsonl(path: str):
    """从 JSONL 文件灌入种子知识"""
    collection = init_collection()
    path_obj = Path(path)
    if not path_obj.exists():
        return

    with path_obj.open("r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            content = f"{item['title']}。{item['description']}。缓解措施：{item.get('mitigation', '')}"
            embedding = embed_text(content)
            collection.insert([
                [item["id"]],
                [item["type"]],
                [item["title"]],
                [content],
                [embedding],
            ])
    collection.flush()
    logger.info("vector_store.seeded", path=path, count=path_obj.stat().st_size)


def search(query: str, top_k: int = 5, attack_type: Optional[str] = None) -> list[dict]:
    """检索威胁情报"""
    collection = init_collection()
    query_embedding = embed_text(query)
    search_params = {"metric_type": "IP", "params": {"nprobe": 10}}

    expr = f'type == "{attack_type}"' if attack_type else None
    results = collection.search(
        data=[query_embedding],
        anns_field="embedding",
        param=search_params,
        limit=top_k,
        expr=expr,
        output_fields=["source_id", "type", "title", "content"],
    )

    hits = []
    for hit in results[0]:
        hits.append({
            "id": hit.id,
            "score": hit.score,
            "source_id": hit.entity.get("source_id"),
            "type": hit.entity.get("type"),
            "title": hit.entity.get("title"),
            "content": hit.entity.get("content"),
        })
    return hits
```

#### Step 3.3：创建 Threat Intel Agent

`agents/threat_intel/state.py`：

```python
from typing import Optional
from typing_extensions import TypedDict


class ThreatIntelState(TypedDict):
    query: str                          # 检索 query
    attack_type: Optional[str]          # 攻击类型过滤
    detection_result: Optional[dict]    # 检测结果（上下文）

    intel_results: list                 # 情报检索结果
    llm_summary: Optional[str]          # LLM 对检索结果的总结

    error_msg: Optional[str]
```

`agents/threat_intel/nodes.py`：

```python
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from agent_core.logger import get_logger
from agent_core.llm_factory import LLMFactory
from knowledge_base.vector_store import search
from agents.threat_intel.prompts import INTEL_SUMMARY_PROMPT
from langchain_core.messages import SystemMessage, HumanMessage

logger = get_logger(__name__)


async def search_node(state: dict) -> dict:
    """检索威胁情报"""
    query = state.get("query", "")
    attack_type = state.get("attack_type")

    if not query:
        detection = state.get("detection_result", {})
        query = f"{detection.get('pred_name', '')} {detection.get('text', '')}"

    results = search(query, top_k=5, attack_type=attack_type)
    logger.info("threat_intel.searched", query_len=len(query), results=len(results))
    return {"intel_results": results}


async def summarize_node(state: dict) -> dict:
    """LLM 总结情报检索结果"""
    results = state.get("intel_results", [])
    if not results:
        return {"llm_summary": "未检索到相关威胁情报。"}

    context = "\n\n".join([
        f"【{r['source_id']}】{r['title']}\n{r['content']}\n相似度：{r['score']:.4f}"
        for r in results
    ])

    prompt = INTEL_SUMMARY_PROMPT.format(query=state.get("query", ""), intel_context=context)
    llm = LLMFactory.get_llm("threat_intel")
    response = await llm.ainvoke([
        SystemMessage(content="你是一个威胁情报分析师。"),
        HumanMessage(content=prompt),
    ])
    summary = response.content if hasattr(response, "content") else str(response)
    return {"llm_summary": summary}
```

`agents/threat_intel/prompts.py`：

```python
INTEL_SUMMARY_PROMPT = """基于以下检索到的威胁情报，回答关于"{query}"的安全分析问题：

{intel_context}

请输出：
1. 检索到的情报与本查询的关联程度
2. 关键发现摘要
3. 需关注的 CVE/攻击模式
4. 参考这些情报的防御建议"""
```

`agents/threat_intel/graph.py` 和 `agents/threat_intel/__init__.py` 参照 Analyze Agent 模式编写。

`api/v1/threat_intel.py`：

```python
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

router = APIRouter()


class IntelRequest(BaseModel):
    query: str = ""
    attack_type: Optional[str] = None


@router.post("/search")
async def intel_search(req: IntelRequest):
    from knowledge_base.vector_store import search
    results = search(req.query, top_k=5, attack_type=req.attack_type)
    return {"success": True, "results": results}


@router.post("/analyze")
async def intel_analyze(req: IntelRequest):
    from main import orchestrator
    from agent_core.orchestrator import AgentRequest, AgentType
    response = await orchestrator.route(
        AgentRequest(agent_type=AgentType.THREAT_INTEL, payload=req.model_dump())
    )
    if not response.success:
        raise HTTPException(status_code=500, detail=response.error_msg)
    return {"success": True, **response.structured}
```

### ✅ Phase 3 完成标志

- [ ] `knowledge_base/` 可连接 Milvus
- [ ] 种子数据成功灌入向量库
- [ ] `POST /api/v1/threat-intel/search` 返回 TOP-K 情报
- [ ] `POST /api/v1/threat-intel/analyze` 返回 LLM 情报分析

---

## 七、Phase 4：Report Agent — 安全报告生成

### 目标

将 Detection + Analyze + Threat Intel 的结果聚合为一份结构化的安全报告。

### 步骤

#### Step 4.1：创建 Report Agent

`agents/report/state.py`：

```python
from typing import Optional
from typing_extensions import TypedDict


class ReportState(TypedDict):
    detection: Optional[dict]
    analysis: Optional[dict]
    threat_intel: Optional[dict]
    request_data: Optional[dict]

    report_markdown: Optional[str]
    report_json: Optional[dict]
    severity: Optional[str]
    risk_score: Optional[float]
```

`agents/report/prompts.py`：

```python
REPORT_TEMPLATE = """# Web 攻击检测与安全分析报告

## 基本信息
- **检测时间**: {timestamp}
- **请求方法**: {method}
- **访问路径**: {url}
- **检测引擎**: {model_type}

## 检测结论
- **攻击类型**: {attack_type}
- **危害等级**: {severity}
- **置信度**: {confidence:.2%}
- **规则调整**: {rule_adjusted}

## 攻击信号
{signals}

## 深度分析
{analysis}

## 威胁情报关联
{threat_intel}

## 类别概率分布
{prob_distribution}

## 修复建议
{repair_advice}

---

*报告由 Security Agent 自动生成*
"""
```

`agents/report/nodes.py`：

```python
import sys, os
from datetime import datetime
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from agent_core.logger import get_logger
from agents.report.prompts import REPORT_TEMPLATE

logger = get_logger(__name__)

SEVERITY_MAP = {
    "sql_injection": "高危",
    "command_execution_or_rce": "高危",
    "xss": "中危",
    "file_inclusion_or_path_traversal": "中危",
    "header_or_protocol_attack": "低危",
    "normal": "安全",
}


def _format_probs(probs: list) -> str:
    return "\n".join([f"- {p['name']}: {p['probability']:.2%}" for p in probs[:6]])


def _format_signals(signals: dict) -> str:
    lines = []
    for k, v in signals.items():
        if isinstance(v, bool):
            lines.append(f"- {k}: {'✅ 检测到' if v else '❌ 未检测'}")
        else:
            lines.append(f"- {k}: {v}")
    return "\n".join(lines)


async def generate_report_node(state: dict) -> dict:
    det = state.get("detection", {}) or {}
    ana = state.get("analysis", {}) or {}
    intel = state.get("threat_intel", {}) or {}
    req = state.get("request_data", {}) or {}

    attack_type = det.get("pred_name", "unknown")
    severity = SEVERITY_MAP.get(attack_type, "未评估")

    report = REPORT_TEMPLATE.format(
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        method=req.get("method", ""),
        url=req.get("url", ""),
        model_type=det.get("ensemble_model", "ensemble") if det.get("ensemble_result") else det.get("model_type", "rf"),
        attack_type=attack_type,
        severity=severity,
        confidence=det.get("confidence", 0),
        rule_adjusted=det.get("rule_adjusted", False),
        signals=_format_signals(det.get("signals", {})),
        analysis=ana.get("analysis_report", "（未执行深度分析）"),
        threat_intel=intel.get("llm_summary", "（未关联威胁情报）"),
        prob_distribution=_format_probs(det.get("class_probabilities", [])),
        repair_advice=_extract_repair_advice(ana.get("analysis_report", "")),
    )

    risk_score = det.get("confidence", 0) * _severity_score(attack_type)

    return {
        "report_markdown": report,
        "report_json": {
            "timestamp": datetime.now().isoformat(),
            "attack_type": attack_type,
            "severity": severity,
            "confidence": det.get("confidence", 0),
            "risk_score": round(risk_score, 4),
            "key_findings": ana.get("key_findings", []),
            "intel_matches": len(intel.get("intel_results", [])),
        },
        "severity": severity,
        "risk_score": round(risk_score, 4),
    }


def _severity_score(attack_type: str) -> float:
    scores = {
        "sql_injection": 0.9,
        "command_execution_or_rce": 1.0,
        "xss": 0.6,
        "file_inclusion_or_path_traversal": 0.5,
        "header_or_protocol_attack": 0.3,
        "normal": 0.0,
    }
    return scores.get(attack_type, 0.5)


def _extract_repair_advice(report: str) -> str:
    if "修复建议" in report:
        parts = report.split("修复建议")
        if len(parts) > 1:
            return "修复建议" + parts[1].split("\n\n")[0]
    return "（报告未包含具体修复建议）"
```

`agents/report/graph.py` 和 `agents/report/__init__.py` 参照前几个 Agent 模式编写。

#### Step 4.2：PipeLine 串联 — Detect + Analyze + Intel → Report

在 `main.py` 中注册串联 Pipeline：

```python
@router.post("/pipeline/full-report")
async def full_report(req: dict):
    """全链路：检测 → 分析 → 情报 → 报告"""
    result = await orchestrator.pipeline(
        AgentRequest(agent_type=AgentType.DETECTION, payload=req),
        chain=[AgentType.DETECTION, AgentType.ANALYZE, AgentType.THREAT_INTEL, AgentType.REPORT],
    )
    if not result.steps[-1].success:
        raise HTTPException(status_code=500, detail=result.steps[-1].error_msg)
    return {"success": True, "report": result.steps[-1].content, "data": result.combined}
```

### ✅ Phase 4 完成标志

- [ ] `POST /api/v1/report/` 返回 Markdown 报告
- [ ] 报告包含检测、分析、情报三个维度的聚合信息
- [ ] `/api/v1/pipeline/full-report` 全链路串联成功

---

## 八、Phase 5：Investigate Agent — 交互式攻击溯源

### 目标

实现一个五阶段状态机对话 Agent，引导用户对攻击事件进行交互式溯源分析。

### 架构

```
Investigate Agent (状态机)
┌───────────────────────────────────────────────┐
│ Stages:                                        │
│                                                │
│ 阶段1:  "概览" — 展示攻击事件基本画像           │
│     ↓                                         │
│ 阶段2:  "深入" — 追问攻击来源、手法细节          │
│     ↓                                         │
│ 阶段3:  "技术" — 分析 payload 构造原理           │
│     ↓                                         │
│ 阶段4:  "防御" — 讨论防御方案与加固措施           │
│     ↓                                         │
│ 阶段5:  "报告" — 生成完整溯源报告并归档           │
└───────────────────────────────────────────────┘
```

### 步骤

#### Step 5.1：状态定义

`agents/investigate/state.py`：

```python
from typing import Optional, Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage


class InvestigateState(TypedDict):
    """交互式攻击溯源状态机"""

    # ── 对话历史 ──
    messages: Annotated[list[BaseMessage], add_messages]

    # ── 会话信息 ──
    session_id: str
    request_id: str

    # ── 上下文数据（从 Detection/Analyze/Report Agent 注入）──
    detection_result: Optional[dict]
    analysis_report: Optional[str]
    report_markdown: Optional[str]

    # ── 阶段控制 ──
    current_stage: int                # 1-5
    stages_completed: list[int]
    stage_data: dict                  # 每个阶段的产出

    # ── 攻击者画像 ──
    attacker_ip: Optional[str]
    attacker_profile: Optional[dict]

    # ── 控制标记 ──
    error_msg: Optional[str]
```

#### Step 5.2：Prompts + Nodes + Graph

`agents/investigate/prompts.py`：

```python
INVESTIGATE_SYSTEM = """你是一个 Web 安全交互式溯源专家。你将引导用户分 5 个阶段深入分析一起攻击事件。

各阶段目标：
1. 概览阶段：展示攻击画像、检测结论、关键数据
2. 深入阶段：追问攻击手法、来源分析
3. 技术阶段：详细解析 payload 和攻击原理
4. 防御阶段：讨论修复和加固方案
5. 报告阶段：汇总生成溯源报告

行为规范：
- 每个阶段先输出该阶段的分析结论，再以 1-2 个引导性问题邀请用户深入
- 不要一次性输出过长内容
- 根据用户反馈动态调整追问方向
- 专业严谨，使用安全领域术语"""
```

`agents/investigate/graph.py`：

```python
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from typing import Literal
from agents.investigate.state import InvestigateState


def _route_by_stage(state: InvestigateState) -> Literal["stage1", "stage2", "stage3", "stage4", "stage5", END]:
    stage = state.get("current_stage", 1)
    return f"stage{stage}"


def _route_next(state: InvestigateState) -> Literal["stage2", "stage3", "stage4", "stage5", "__end__"]:
    current = state.get("current_stage", 1)
    if current >= 5:
        return END
    return f"stage{current + 1}"


def build_investigate_graph():
    from agents.investigate.nodes import (
        stage1_overview, stage2_deep_dive, stage3_technical,
        stage4_defense, stage5_report, transition_node,
    )

    builder = StateGraph(InvestigateState)

    builder.add_node("stage1", stage1_overview)
    builder.add_node("stage2", stage2_deep_dive)
    builder.add_node("stage3", stage3_technical)
    builder.add_node("stage4", stage4_defense)
    builder.add_node("stage5", stage5_report)
    builder.add_node("transition", transition_node)

    builder.add_conditional_edges(START, _route_by_stage)
    builder.add_edge("stage1", "transition")
    builder.add_edge("stage2", "transition")
    builder.add_edge("stage3", "transition")
    builder.add_edge("stage4", "transition")
    builder.add_conditional_edges("transition", _route_next)
    builder.add_edge("stage5", END)

    memory = MemorySaver()
    return builder.compile(checkpointer=memory)
```

`agents/investigate/nodes.py`（核心实现）：

```python
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from agent_core.logger import get_logger
from agent_core.llm_factory import LLMFactory
from agent_core.memory import get_attacker_profile, update_attacker_profile
from agents.investigate.prompts import INVESTIGATE_SYSTEM
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

logger = get_logger(__name__)

_STAGE_PROMPTS = {
    1: "## 阶段 1：攻击概览\n\n{profile}\n\n{detection_summary}\n\n请问您对这个攻击事件有什么初步看法？或者是否已确认这是一次真实攻击？",
    2: "## 阶段 2：深入分析\n\n攻击画像：{attacker_profile}\n\n基于已有数据，我们来深入分析攻击来源和手法。\n\n{analysis_excerpt}\n\n您认为攻击者的主要动机是什么？是否有相关线索？",
    3: "## 阶段 3：技术解析\n\n我们现在深入分析攻击的 payload 和技术原理。\n\n{analysis_report}\n\n有什么技术细节需要我进一步解释吗？",
    4: "## 阶段 4：防御建议\n\n基于前面分析，以下是建议的防御方案。\n\n{defense_suggestions}\n\n您觉得哪些措施最优先实施？",
    5: "## 阶段 5：溯源报告\n\n{full_report}\n\n溯源报告已生成完毕。是否需要导出或进行其他操作？",
}


async def _call_llm(system: str, prompt: str) -> str:
    llm = LLMFactory.get_llm("investigate")
    response = await llm.ainvoke([SystemMessage(content=system), HumanMessage(content=prompt)])
    return response.content if hasattr(response, "content") else str(response)


async def stage1_overview(state: dict) -> dict:
    det = state.get("detection_result", {}) or {}
    profile = get_attacker_profile(state.get("attacker_ip", "unknown"))

    detection_summary = (
        f"攻击类型：{det.get('pred_name', 'unknown')}\n"
        f"置信度：{det.get('confidence', 0):.2%}\n"
        f"规则调整：{det.get('rule_adjusted', False)}"
    )
    profile_text = f"IP：{profile['ip']}\n历史攻击次数：{profile['attack_count']}\n攻击类型分布：{profile['attack_types']}"

    prompt = _STAGE_PROMPTS[1].format(profile=profile_text, detection_summary=detection_summary)
    content = await _call_llm(INVESTIGATE_SYSTEM, prompt)

    return {
        "messages": [AIMessage(content=content)],
        "current_stage": 1,
        "stages_completed": [1],
        "stage_data": {**state.get("stage_data", {}), "overview": content},
    }


async def transition_node(state: dict) -> dict:
    """判断是否可进入下一阶段"""
    current = state.get("current_stage", 1)
    next_stage = min(current + 1, 5)
    return {"current_stage": next_stage}


# stage2～stage5 参照 stage1 模式实现
```

#### Step 5.3：API + SSE（流式对话）

`api/v1/investigate.py`：

```python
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
async def investigate_chat(req: InvestiateRequest):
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
        stages_completed=structured.get("stages_completed", [1]),
    )
```

### ✅ Phase 5 完成标志

- [ ] `POST /api/v1/investigate/chat` 返回分阶段引导消息
- [ ] 阶段自动推进（1→2→3→4→5）
- [ ] 每个阶段输出不同的分析视角
- [ ] 攻击者画像随对话更新

---

## 九、验证与测试

### 9.1 各 Phase 测试命令

```bash
# Phase 0 验证
curl http://localhost:8000/health

# Phase 1 验证
curl -X POST http://localhost:8000/api/v1/detection/ \
  -H "Content-Type: application/json" \
  -d '{"method":"GET","url":"/search.php?q=%27%20or%201%3D1--","body":"","model_type":"ensemble"}'

# Phase 2 验证（需配置 LLM_API_KEY）
curl -X POST http://localhost:8000/api/v1/analyze/ \
  -H "Content-Type: application/json" \
  -d '{"method":"GET","url":"/search.php?q=%27%20or%201%3D1--"}'

# Phase 3 验证
curl -X POST http://localhost:8000/api/v1/threat-intel/search \
  -H "Content-Type: application/json" \
  -d '{"query":"SQL注入参数注入","attack_type":"sql_injection"}'

# Phase 4 验证
curl -X POST http://localhost:8000/api/v1/pipeline/full-report \
  -H "Content-Type: application/json" \
  -d '{"method":"GET","url":"/search.php?q=%27%20or%201%3D1--"}'

# Phase 5 验证
curl -X POST http://localhost:8000/api/v1/investigate/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id":"test-001","message":"分析这个攻击事件","attacker_ip":"192.168.1.100"}'
```

### 9.2 回归测试

确保现有功能不受影响：

```bash
# 原有 RF API 仍可用
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"method":"GET","url":"/"}'

# 原有 Streamlit 前端可启动
streamlit run app.py

# BERT 训练脚本可执行
python bert_model.py --mode train

# RF 训练脚本可执行
python rf_model.py
```

---

## 十、附录

### 附录 A：文件变更清单

| 文件 | 操作 | 所属 Phase |
|------|:----:|:----------:|
| `agent_core/__init__.py` | 新增 | P0 |
| `agent_core/config.py` | 新增 | P0 |
| `agent_core/logger.py` | 新增 | P0 |
| `agent_core/exceptions.py` | 新增 | P0 |
| `agent_core/retry.py` | 新增 | P0 |
| `agent_core/llm_factory.py` | 新增 | P0 |
| `agent_core/memory.py` | 新增 | P0 |
| `agent_core/orchestrator.py` | 新增 | P0 |
| `main.py` | 新增 | P0 |
| `api/__init__.py` | 新增 | P0 |
| `api/router.py` | 新增 | P0 |
| `api/v1/__init__.py` | 新增 | P0 |
| `api/v1/detection.py` | 新增 | P1 |
| `agents/detection/*` | 新增 5 文件 | P1 |
| `api/v1/analyze.py` | 新增 | P2 |
| `agents/analyze/*` | 新增 5 文件 | P2 |
| `knowledge_base/*` | 新增 4 文件 | P3 |
| `api/v1/threat_intel.py` | 新增 | P3 |
| `agents/threat_intel/*` | 新增 5 文件 | P3 |
| `api/v1/report.py` | 新增 | P4 |
| `agents/report/*` | 新增 5 文件 | P4 |
| `api/v1/investigate.py` | 新增 | P5 |
| `agents/investigate/*` | 新增 5 文件 | P5 |
| `requirements-agent.txt` | 新增 | P0 |
| `docker-compose.yml` | 新增 | P0 |
| `.env.example` | 新增 | P0 |
| `app.py` | 修改（加 ensemble 选项） | P1 |

### 附录 B：与 EduAgent 的架构对应关系

| EduAgent 模块 | 本项目的对应 |
|-------------|-------------|
| `core/orchestrator.py` | `agent_core/orchestrator.py` |
| `core/llm_factory.py` | `agent_core/llm_factory.py` |
| `core/retry.py` | `agent_core/retry.py` |
| `core/exceptions.py` | `agent_core/exceptions.py` |
| `core/logger.py` | `agent_core/logger.py` |
| `core/memory.py` | `agent_core/memory.py` |
| `agents/qa/*` | `agents/threat_intel/*`（RAG 检索） |
| `agents/exam/*` | `agents/detection/*`（多模型评估） |
| `agents/resume/*` | `agents/report/*`（结构化报告） |
| `agents/interview/*` | `agents/investigate/*`（状态机对话） |
| MCP 知识库服务 | `knowledge_base/`（Milvus 向量库） |

### 附录 C：环境准备

```bash
# 1. Python 3.11+
python --version

# 2. 安装基础依赖（已有）
pip install -r requirements.txt

# 3. 安装 Agent 额外依赖
pip install -r requirements-agent.txt

# 4. 配置 LLM API Key
cp .env.example .env
# 编辑 .env 填入 LLM_API_KEY

# 5. 启动 Milvus（Phase 3 需要）
docker-compose up -d milvus

# 6. 启动 FastAPI
python -m uvicorn main:app --reload

# 7. 启动 Streamlit（可选，与 FastAPI 并存）
streamlit run app.py --server.port 8501
```

### 附录 D：常见问题

**Q: 当前项目已经有 Flask API（api.py），新增 FastAPI 会冲突吗？**

A: 不会。Flask 运行在端口 5000（原有），FastAPI 运行在端口 8000（新增），两者共存。Flask 提供原有兼容接口，FastAPI 提供 Agent 化新接口。后续可逐步迁移。

**Q: 没有 GPU 能跑吗？**

A: 可以。RF 模型完全不需要 GPU。BERT 推理在 CPU 上也可运行（速度较慢）。LLM 通过 API 调用，和 GPU 无关。Milvus 在 CPU 上即可运行。

**Q: LLM API Key 必须用 DeepSeek 吗？**

A: 不是。`llm_factory.py` 支持任何 OpenAI 兼容接口，只需修改 `.env` 中的 `LLM_BASE_URL` 和 `LLM_API_KEY` 即可切换为 ChatGPT、通义千问、文心一言等。

---

> **编写**: 基于 EduAgent 架构的升级方案
> **版本**: v1.0
> **适用**: Web_Attack_Detection_and_Classification 项目
