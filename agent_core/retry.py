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
