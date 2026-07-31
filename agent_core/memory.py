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
