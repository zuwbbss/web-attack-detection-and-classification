"""Analyze Agent 节点函数"""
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
