from __future__ import annotations

import json
import pickle
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data_preprocess import compose_text, normalize_text

BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
DATA_DIR = OUTPUTS_DIR / "data"
RF_MODEL_PATH = OUTPUTS_DIR / "rf" / "rf_model.pkl"
BERT_MODEL_DIR = OUTPUTS_DIR / "bert" / "best_model"
DEFAULT_MODEL_TYPE = "rf"
REQUEST_FIELDS = ("method", "url", "user_agent", "refer", "body")
PATH_TRAVERSAL_PATTERNS = (
    "../",
    "..\\",
    "%2e%2e%2f",
    "%2e%2e/",
    "..%2f",
    "%252e%252e%252f",
)
FILE_INCLUSION_KEYWORDS = (
    "/etc/passwd",
    "win.ini",
    "boot.ini",
    "/proc/self",
    "php://",
    "file://",
    "..;/",
)
SQLI_PATTERNS = (
    " union select ",
    " or 1=1",
    " and 1=1",
    "' or '",
    "--",
    " sleep(",
    "benchmark(",
)
XSS_PATTERNS = (
    "<script",
    "javascript:",
    "onerror=",
    "onload=",
    "<img",
    "<svg",
)
RCE_PATTERNS = (
    ";whoami",
    "&&whoami",
    "|whoami",
    "$(id)",
    "`id`",
    "cmd=",
    "/bin/sh",
    "powershell",
)
NORMAL_PATH_HINTS = {
    "/",
    "/index",
    "/index.php",
    "/home",
    "/login",
    "/logout",
    "/register",
    "/search",
    "/products",
    "/product",
    "/cart",
    "/user",
    "/profile",
    "/api/login",
}
NORMAL_FORM_KEYS = {
    "username",
    "password",
    "email",
    "token",
    "remember",
    "keyword",
    "q",
}


@lru_cache(maxsize=1)
def load_label_config() -> dict[int, str]:
    path = DATA_DIR / "label_config.json"
    if not path.exists():
        raise FileNotFoundError(f"未找到标签配置文件: {path}")
    raw_config = json.loads(path.read_text(encoding="utf-8"))
    return {int(key): str(value) for key, value in raw_config.items()}


@lru_cache(maxsize=1)
def load_rf_pipeline():
    if not RF_MODEL_PATH.exists():
        raise FileNotFoundError(f"未找到 RF 模型文件: {RF_MODEL_PATH}")
    with RF_MODEL_PATH.open("rb") as file:
        return pickle.load(file)


@lru_cache(maxsize=1)
def load_bert_artifacts():
    if not BERT_MODEL_DIR.exists():
        raise FileNotFoundError(f"未找到 BERT 模型目录: {BERT_MODEL_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_MODEL_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device


@lru_cache(maxsize=1)
def load_metrics_summary() -> dict[str, dict]:
    summaries: dict[str, dict] = {}
    mapping = {
        "rf": OUTPUTS_DIR / "rf" / "rf_metrics.json",
        "bert": OUTPUTS_DIR / "bert" / "bert_metrics.json",
    }
    for model_type, path in mapping.items():
        if path.exists():
            summaries[model_type] = json.loads(path.read_text(encoding="utf-8"))
    return summaries


def resolve_model_type(model_type: str | None) -> str:
    candidate = normalize_text(model_type).lower() or DEFAULT_MODEL_TYPE
    if candidate not in {"rf", "bert"}:
        raise ValueError("model_type 仅支持 rf 或 bert")
    if candidate == "bert" and not BERT_MODEL_DIR.exists():
        raise FileNotFoundError(f"未找到 BERT 模型目录: {BERT_MODEL_DIR}")
    if candidate == "rf" and not RF_MODEL_PATH.exists():
        raise FileNotFoundError(f"未找到 RF 模型文件: {RF_MODEL_PATH}")
    return candidate


def normalize_request_url(value: str) -> str:
    text = normalize_text(value)
    if not text:
        return ""
    parsed = urlsplit(text)
    if parsed.scheme or parsed.netloc:
        path = parsed.path or "/"
        query = parsed.query
        fragment = parsed.fragment
        normalized = path
        if query:
            normalized += f"?{query}"
        if fragment:
            normalized += f"#{fragment}"
        return normalized
    return text


def normalize_request_body(value: str) -> str:
    text = normalize_text(value)
    if not text:
        return ""
    return text.replace("&amp;", "&")


def build_request_data(data: dict) -> dict[str, str]:
    request_data = {field: normalize_text(data.get(field)) for field in REQUEST_FIELDS}
    request_data["url"] = normalize_request_url(request_data["url"])
    request_data["refer"] = normalize_request_url(request_data["refer"])
    request_data["body"] = normalize_request_body(request_data["body"])
    return request_data


def extract_request_signals(request_data: dict[str, str]) -> dict:
    method = request_data["method"].upper()
    url = request_data["url"]
    body = request_data["body"]
    refer = request_data["refer"]
    user_agent = request_data["user_agent"]

    url_lower = url.lower()
    body_lower = body.lower()
    refer_lower = refer.lower()
    user_agent_lower = user_agent.lower()
    combined = " ".join([method.lower(), url_lower, body_lower, refer_lower, user_agent_lower])

    parsed_url = urlsplit(url)
    path = (parsed_url.path or "/").lower()
    query_pairs = parse_qsl(parsed_url.query, keep_blank_values=True)
    body_pairs = parse_qsl(body, keep_blank_values=True)
    body_keys = {key.lower() for key, _ in body_pairs if key}

    signals = {
        "path": path,
        "has_path_traversal": any(pattern in combined for pattern in PATH_TRAVERSAL_PATTERNS),
        "has_file_inclusion": any(keyword in combined for keyword in FILE_INCLUSION_KEYWORDS),
        "has_sqli": any(pattern in combined for pattern in SQLI_PATTERNS),
        "has_xss": any(pattern in combined for pattern in XSS_PATTERNS),
        "has_rce": any(pattern in combined for pattern in RCE_PATTERNS),
        "has_scanner_ua": any(token in user_agent_lower for token in ("sqlmap", "masscan", "nikto", "nmap", "acunetix")),
        "is_login_flow": path in {"/login", "/register", "/user/login", "/api/login"},
        "is_normal_path": path in NORMAL_PATH_HINTS,
        "query_pairs": query_pairs,
        "body_keys": body_keys,
        "body_has_basic_form": bool(body_keys & NORMAL_FORM_KEYS),
    }
    return signals


def apply_rule_based_adjustment(result: dict, request_data: dict[str, str]) -> dict:
    adjusted = dict(result)
    probabilities = [dict(item) for item in result.get("class_probabilities", [])]
    if not probabilities:
        return adjusted

    label_config = load_label_config()
    name_to_label = {name: label for label, name in label_config.items()}
    signals = extract_request_signals(request_data)

    boosts: dict[str, float] = {}
    if signals["has_path_traversal"] or signals["has_file_inclusion"]:
        boosts["file_inclusion_or_path_traversal"] = 0.35
    if signals["has_sqli"]:
        boosts["sql_injection"] = 0.35
    if signals["has_xss"]:
        boosts["xss"] = 0.35
    if signals["has_rce"]:
        boosts["command_execution_or_rce"] = 0.35
    if signals["has_scanner_ua"]:
        boosts["header_or_protocol_attack"] = 0.3

    if not boosts and signals["is_normal_path"] and not signals["has_scanner_ua"]:
        if signals["is_login_flow"] and signals["body_has_basic_form"]:
            boosts["normal"] = 0.4
        elif signals["path"] == "/" or signals["query_pairs"] or not request_data["body"]:
            boosts["normal"] = 0.22

    if not boosts:
        return adjusted

    scores = {item["name"]: float(item["probability"]) for item in probabilities}
    for class_name, delta in boosts.items():
        if class_name in scores:
            scores[class_name] += delta

    total = sum(scores.values())
    if total <= 0:
        return adjusted

    rebuilt: list[dict] = []
    for class_name, score in scores.items():
        label = name_to_label[class_name]
        rebuilt.append(
            {
                "label": label,
                "name": class_name,
                "probability": round(score / total, 6),
            }
        )
    rebuilt.sort(key=lambda item: item["probability"], reverse=True)
    top_result = rebuilt[0]

    adjusted["pred_label"] = int(top_result["label"])
    adjusted["pred_name"] = top_result["name"]
    adjusted["confidence"] = top_result["probability"]
    adjusted["class_probabilities"] = rebuilt
    adjusted["rule_adjusted"] = True
    return adjusted


def build_text_from_payload(data: dict) -> tuple[str, dict[str, str]]:
    raw_text = normalize_text(data.get("text"))
    request_data = build_request_data(data)
    if raw_text:
        return raw_text, request_data
    text = compose_text(
        request_data["method"],
        request_data["user_agent"],
        request_data["url"],
        request_data["refer"],
        request_data["body"],
    )
    return text, request_data


def format_probabilities(probabilities: list[float], label_config: dict[int, str]) -> list[dict]:
    items: list[dict] = []
    for label, probability in enumerate(probabilities):
        items.append(
            {
                "label": label,
                "name": label_config.get(label, f"class_{label}"),
                "probability": round(float(probability), 6),
            }
        )
    items.sort(key=lambda item: item["probability"], reverse=True)
    return items


def predict_with_rf(text: str, label_config: dict[int, str]) -> dict:
    pipeline = load_rf_pipeline()
    pred_label = int(pipeline.predict([text])[0])
    confidence = None
    class_probabilities: list[dict] = []
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba([text])[0].tolist()
        class_probabilities = format_probabilities(probabilities, label_config)
        confidence = class_probabilities[0]["probability"] if class_probabilities else None
    return {
        "pred_label": pred_label,
        "pred_name": label_config.get(pred_label, f"class_{pred_label}"),
        "confidence": round(float(confidence), 6) if confidence is not None else None,
        "class_probabilities": class_probabilities,
    }


@torch.no_grad()
def predict_with_bert(text: str, label_config: dict[int, str]) -> dict:
    tokenizer, model, device = load_bert_artifacts()
    encoded = tokenizer(
        text,
        max_length=256,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    logits = model(**encoded).logits
    probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()
    class_probabilities = format_probabilities(probabilities, label_config)
    top_result = class_probabilities[0]
    return {
        "pred_label": int(top_result["label"]),
        "pred_name": top_result["name"],
        "confidence": top_result["probability"],
        "class_probabilities": class_probabilities,
    }


def predict(data: dict) -> dict:
    try:
        if not isinstance(data, dict):
            raise ValueError("输入数据必须是 JSON 对象")
        text, request_data = build_text_from_payload(data)
        if not text.strip():
            raise ValueError("请提供 text 或完整的请求字段")
        label_config = load_label_config()
        model_type = resolve_model_type(data.get("model_type"))
        if model_type == "bert":
            result = predict_with_bert(text, label_config)
        else:
            result = predict_with_rf(text, label_config)
        result = apply_rule_based_adjustment(result, request_data)
        return {
            "model_type": model_type,
            "text": text,
            "request_data": request_data,
            "label_config": [{"label": key, "name": value} for key, value in sorted(label_config.items())],
            "metrics_summary": load_metrics_summary(),
            **result,
        }
    except Exception as exc:
        return {"error": str(exc)}
