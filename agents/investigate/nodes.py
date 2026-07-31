"""Investigate Agent 节点函数"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from agent_core.logger import get_logger
from agent_core.llm_factory import LLMFactory
from agent_core.memory import get_attacker_profile
from agents.investigate.prompts import INVESTIGATE_SYSTEM
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

logger = get_logger(__name__)

_STAGE_PROMPTS = {
    1: "## 阶段 1：攻击概览\n\n{profile}\n\n{detection_summary}\n\n用户补充：{user_message}\n\n请问您对这个攻击事件有什么初步看法？或者是否已确认这是一次真实攻击？",
    2: "## 阶段 2：深入分析\n\n攻击画像：{attacker_profile}\n\n基于已有数据，我们来深入分析攻击来源和手法。\n\n{analysis_excerpt}\n\n用户补充：{user_message}\n\n您认为攻击者的主要动机是什么？是否有相关线索？",
    3: "## 阶段 3：技术解析\n\n我们现在深入分析攻击的 payload 和技术原理。\n\n{analysis_report}\n\n用户补充：{user_message}\n\n有什么技术细节需要我进一步解释吗？",
    4: "## 阶段 4：防御建议\n\n基于前面分析，以下是建议的防御方案。\n\n{defense_suggestions}\n\n用户补充：{user_message}\n\n您觉得哪些措施最优先实施？",
    5: "## 阶段 5：溯源报告\n\n{full_report}\n\n用户补充：{user_message}\n\n溯源报告已生成完毕。是否需要导出或进行其他操作？",
}


def _get_last_user_message(state: dict) -> str:
    """获取用户最近一条消息"""
    messages = state.get("messages", [])
    for m in reversed(messages):
        if getattr(m, "type", "") == "human":
            return str(m.content)
    return ""


async def _call_llm(system: str, prompt: str) -> str:
    llm = LLMFactory.get_llm("investigate")
    response = await llm.ainvoke([SystemMessage(content=system), HumanMessage(content=prompt)])
    return response.content if hasattr(response, "content") else str(response)


def _profile_text(state: dict) -> str:
    """格式化攻击者画像"""
    ip = state.get("attacker_ip", "unknown")
    profile = get_attacker_profile(ip)
    return (
        f"IP：{profile['ip']}\n"
        f"历史攻击次数：{profile['attack_count']}\n"
        f"攻击类型分布：{profile['attack_types']}"
    )


def _detection_summary(state: dict) -> str:
    det = state.get("detection_result", {}) or {}
    return (
        f"攻击类型：{det.get('pred_name', 'unknown')}\n"
        f"置信度：{det.get('confidence', 0):.2%}\n"
        f"规则调整：{det.get('rule_adjusted', False)}"
    )


async def _run_stage(state: dict, stage: int, prompt_key: str, format_kwargs: dict) -> dict:
    """通用阶段执行：调用 LLM 并更新状态"""
    user_message = _get_last_user_message(state)
    template = _STAGE_PROMPTS[stage].format(user_message=user_message, **format_kwargs)
    content = await _call_llm(INVESTIGATE_SYSTEM, template)

    stages_completed = list(state.get("stages_completed", []))
    if stage not in stages_completed:
        stages_completed.append(stage)
    stage_data = dict(state.get("stage_data", {}))
    stage_data[prompt_key] = content

    logger.info("investigate.stage_done", stage=stage)
    return {
        "messages": [AIMessage(content=content)],
        "stages_completed": stages_completed,
        "stage_data": stage_data,
    }


async def stage1_overview(state: dict) -> dict:
    """阶段1：攻击概览"""
    return await _run_stage(state, 1, "overview", {
        "profile": _profile_text(state),
        "detection_summary": _detection_summary(state),
    })


async def stage2_deep_dive(state: dict) -> dict:
    """阶段2：深入分析"""
    analysis = state.get("analysis_report", "") or "（未提供深度分析报告）"
    excerpt = analysis[:500] + ("..." if len(analysis) > 500 else "")
    return await _run_stage(state, 2, "deep_dive", {
        "attacker_profile": _profile_text(state),
        "analysis_excerpt": excerpt,
    })


async def stage3_technical(state: dict) -> dict:
    """阶段3：技术解析"""
    analysis = state.get("analysis_report", "") or "（未提供深度分析报告）"
    return await _run_stage(state, 3, "technical", {
        "analysis_report": analysis,
    })


async def stage4_defense(state: dict) -> dict:
    """阶段4：防御建议"""
    analysis = state.get("analysis_report", "") or ""
    suggestions = _extract_defense_suggestions(analysis)
    return await _run_stage(state, 4, "defense", {
        "defense_suggestions": suggestions,
    })


async def stage5_report(state: dict) -> dict:
    """阶段5：溯源报告"""
    det = state.get("detection_result", {}) or {}
    full_report = (
        f"攻击类型：{det.get('pred_name', 'unknown')}\n"
        f"置信度：{det.get('confidence', 0):.2%}\n\n"
        f"深度分析：{state.get('analysis_report', '（未执行）')}\n\n"
        f"各阶段产出：{state.get('stage_data', {})}"
    )
    return await _run_stage(state, 5, "report", {
        "full_report": full_report[:800],
    })


async def transition_node(state: dict) -> dict:
    """推进到下一阶段（每次调用只前进一阶段，保证交互性）"""
    current = state.get("current_stage", 1)
    next_stage = min(current + 1, 5)
    return {"current_stage": next_stage}


def _extract_defense_suggestions(analysis: str) -> str:
    """从分析报告中提取防御建议部分"""
    if "修复建议" in analysis:
        parts = analysis.split("修复建议")
        if len(parts) > 1:
            return "修复建议" + parts[1][:500]
    return "（未提取到具体防御建议，请结合检测结果讨论加固方案）"
