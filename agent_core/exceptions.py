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
