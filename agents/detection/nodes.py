"""Detection Agent 节点函数"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from agent_core.logger import get_logger
from agents.detection.state import DetectionState

# 复用现有模块
from predict_fun import (
    build_text_from_payload, extract_request_signals,
    predict_with_rf, predict_with_bert,
    apply_rule_based_adjustment, load_label_config,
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
        if total > 0:
            normalized = {k: v / total for k, v in ensemble_probs.items()}
        else:
            normalized = {k: 1.0 / len(ensemble_probs) for k in ensemble_probs}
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
