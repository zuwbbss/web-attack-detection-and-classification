"""Report Agent 节点函数"""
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
    return "\n".join(lines) if lines else "- 无"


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
        model_type=det.get("model_type", "ensemble"),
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
    logger.info("report.generated", attack_type=attack_type, severity=severity)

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
