from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from predict_fun import predict

# ───────────────────────── 常量配置 ─────────────────────────
BASE_DIR = Path(__file__).resolve().parent
FASTAPI_BASE = "http://localhost:8000"
AGENT_API = f"{FASTAPI_BASE}/api/v1"

SAMPLE_PAYLOAD = {
    "method": "GET",
    "url": "/search.php?q=%27%20or%201%3D1--",
    "user_agent": "Mozilla/5.0",
    "refer": "http://example.com/login",
    "body": "username=admin&password=test",
}
LABEL_DESCRIPTIONS = {
    "normal": "普通请求，没有明显攻击特征。",
    "sql_injection": "包含 SQL 关键字拼接、注释符或布尔盲注等模式。",
    "file_inclusion_or_path_traversal": "包含目录穿越、敏感文件探测或文件包含行为。",
    "command_execution_or_rce": "包含命令拼接、代码执行或远程执行载荷特征。",
    "header_or_protocol_attack": "包含异常头部、协议层探测或畸形请求模式。",
    "xss": "包含脚本标签、事件注入或 HTML/JS 片段。",
}
MODEL_FORMAT = {
    "rf": "RF",
    "bert": "BERT",
    "ensemble": "RF+BERT 融合",
}


st.set_page_config(
    page_title="Web 攻击检测与分类系统",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ───────────────────────── Agent 服务客户端 ─────────────────────────
def _httpx():
    """惰性导入 httpx：未安装时仅 Agent 功能不可用，不影响基础检测"""
    try:
        import httpx
        return httpx
    except ImportError:
        return None


def check_agent_service() -> bool:
    """检查 Agent 服务（FastAPI）是否可用"""
    client = _httpx()
    if client is None:
        return False
    try:
        resp = client.get(f"{FASTAPI_BASE}/health", timeout=3)
        return resp.status_code == 200
    except Exception:
        return False


def call_agent_api(path: str, payload: dict) -> dict | None:
    """调用 FastAPI Agent 接口，失败返回 None"""
    client = _httpx()
    if client is None:
        st.error("未安装 httpx，无法调用 Agent 服务。请执行：`pip install -r requirements-agent.txt`")
        return None
    try:
        resp = client.post(f"{AGENT_API}{path}", json=payload, timeout=120)
        return resp.json()
    except Exception as e:
        st.error(f"Agent 服务调用失败：{e}")
        return None


def agent_unavailable_hint() -> None:
    st.error(
        "Agent 服务未启动或不可用。请先运行：`python -m uvicorn main:app --reload`，"
        "并确认 `.env` 已配置 LLM_API_KEY。"
    )


# ───────────────────────── 数据加载 ─────────────────────────
@st.cache_data(show_spinner=False)
def load_project_summary() -> dict:
    dataset_path = BASE_DIR / "outputs" / "data" / "dataset_stats.json"
    if not dataset_path.exists():
        return {}
    return json.loads(dataset_path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_label_summary() -> list[dict]:
    result = predict({"text": "METHOD=[GET] URL=[/] UA=[] REFER=[] BODY=[]"})
    if "error" in result:
        return []
    return result.get("label_config", [])


# ───────────────────────── 通用渲染组件 ─────────────────────────
def render_metric_card(label: str, value: str, help_text: str | None = None) -> None:
    st.metric(label, value, help=help_text)


def render_prediction_overview(result: dict) -> None:
    label_name = result["pred_name"]
    confidence = result.get("confidence")
    description = LABEL_DESCRIPTIONS.get(label_name, "暂无该类别说明。")

    if label_name == "normal":
        st.success(f"预测结果：{label_name}")
    else:
        st.error(f"预测结果：{label_name}")

    col1, col2, col3 = st.columns(3)
    with col1:
        render_metric_card("模型", MODEL_FORMAT.get(result["model_type"], result["model_type"].upper()))
    with col2:
        render_metric_card("类别编号", str(result["pred_label"]))
    with col3:
        render_metric_card("置信度", f"{confidence:.2%}" if confidence is not None else "暂无")

    st.caption(description)


def render_probability_table(result: dict) -> None:
    probabilities = result.get("class_probabilities", [])
    if not probabilities:
        st.info("当前模型未返回类别概率分布。")
        return
    st.subheader("类别概率分布")
    for item in probabilities:
        st.write(f"`{item['name']}`")
        st.progress(float(item["probability"]), text=f"{item['probability']:.2%}")


def render_metrics_summary(result: dict) -> None:
    metrics_summary = result.get("metrics_summary", {})
    if not metrics_summary:
        return
    st.subheader("已训练模型指标")
    tabs = st.tabs([name.upper() for name in metrics_summary.keys()])
    for tab, (model_name, metrics) in zip(tabs, metrics_summary.items()):
        with tab:
            col1, col2, col3 = st.columns(3)
            with col1:
                render_metric_card("Accuracy", f"{metrics.get('accuracy', 0):.4f}")
            with col2:
                render_metric_card("Macro F1", f"{metrics.get('macro_f1', 0):.4f}")
            with col3:
                render_metric_card("Weighted F1", f"{metrics.get('weighted_f1', 0):.4f}")


# ───────────────────────── 面板 1：检测 ─────────────────────────
def render_detection_tab() -> None:
    st.subheader("检测面板")
    st.caption("输入一条 HTTP 请求特征，基于 RF / BERT / 融合模型完成攻击检测与分类。")

    hero1, hero2, hero3 = st.columns(3)
    with hero1:
        render_metric_card("任务类型", "多分类")
    with hero2:
        render_metric_card("默认模型", "RF")
    with hero3:
        render_metric_card("融合模式", "RF+BERT")

    left_col, right_col = st.columns([1.2, 1])

    with left_col:
        input_mode = st.radio("输入方式", ["结构化字段", "原始文本"], horizontal=True, key="det_input_mode")
        model_type = st.selectbox(
            "选择模型",
            ["rf", "bert", "ensemble"],
            format_func=lambda value: MODEL_FORMAT.get(value, value.upper()),
        )

        if st.button("填充示例请求", use_container_width=True, key="det_fill_sample"):
            for key, value in SAMPLE_PAYLOAD.items():
                st.session_state[f"field_{key}"] = value
            st.session_state["raw_text"] = ""

        if input_mode == "结构化字段":
            method = st.selectbox("Method", ["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS"], key="field_method")
            url = st.text_input("URL", key="field_url", placeholder="/index.php?id=1")
            user_agent = st.text_input("User-Agent", key="field_user_agent", placeholder="Mozilla/5.0")
            refer = st.text_input("Referer", key="field_refer", placeholder="http://example.com")
            body = st.text_area("Body", key="field_body", placeholder="username=admin&password=123456", height=180)
            payload = {
                "model_type": model_type,
                "method": method,
                "url": url,
                "user_agent": user_agent,
                "refer": refer,
                "body": body,
            }
        else:
            raw_text = st.text_area(
                "统一文本",
                key="raw_text",
                height=260,
                placeholder="METHOD=[GET] URL=[/index.php?id=1] UA=[Mozilla/5.0] REFER=[] BODY=[]",
            )
            payload = {
                "model_type": model_type,
                "text": raw_text,
            }

        submit = st.button("开始检测", type="primary", use_container_width=True)

    with right_col:
        st.subheader("使用提示")
        st.markdown(
            "\n".join(
                [
                    "- `RF` 推理更轻量，适合课堂演示和快速测试。",
                    "- `BERT` 表达能力更强，但推理耗时通常更高。",
                    "- `RF+BERT 融合` 走 Agent 多模型集成检测（需 FastAPI 服务）。",
                    "- 结构化字段模式适合手工录入请求样本。",
                    "- 原始文本模式适合直接粘贴预处理后的统一格式。",
                ]
            )
        )

    if submit:
        if model_type == "ensemble":
            with st.spinner("Agent 多模型融合检测中..."):
                result = call_agent_api("/detection/", payload)
            if result and result.get("success"):
                # Agent 检测结果补充 v1.0 渲染所需字段
                result.update({"model_type": "ensemble", "metrics_summary": {}})
                render_agent_detection(result)
            elif result is None:
                agent_unavailable_hint()
            else:
                st.error(f"检测失败：{result.get('error_msg', '未知错误')}")
        else:
            with st.spinner("正在分析请求特征..."):
                result = predict(payload)
            if "error" in result:
                st.error(f"预测失败：{result['error']}")
            else:
                st.markdown("---")
                render_prediction_overview(result)
                result_col1, result_col2 = st.columns([1.1, 0.9])
                with result_col1:
                    st.subheader("模型输入文本")
                    st.code(result["text"], language="text")
                    st.subheader("结构化请求视图")
                    st.json(result["request_data"], expanded=False)
                with result_col2:
                    render_probability_table(result)
                render_metrics_summary(result)


def render_agent_detection(result: dict) -> None:
    """渲染 Agent 检测结果（含信号与规则调整信息）"""
    st.markdown("---")
    render_prediction_overview(result)
    result_col1, result_col2 = st.columns([1.1, 0.9])
    with result_col1:
        if result.get("text"):
            st.subheader("模型输入文本")
            st.code(result["text"], language="text")
        if result.get("request_data"):
            st.subheader("结构化请求视图")
            st.json(result["request_data"], expanded=False)
        if result.get("signals"):
            st.subheader("规则信号")
            signals = result["signals"]
            st.json({k: v for k, v in signals.items() if v}, expanded=False)
    with result_col2:
        render_probability_table(result)
        st.caption(f"规则调整：{'✅ 已触发' if result.get('rule_adjusted') else '❌ 未触发'}")


# ───────────────────────── 面板 2：分析 ─────────────────────────
def render_analyze_tab() -> None:
    st.subheader("分析面板")
    st.caption("基于检测结果，由 LLM 输出攻击原理、Payload 解析、受影响参数与修复建议。")

    if not check_agent_service():
        agent_unavailable_hint()
        return

    with st.form("analyze_form"):
        method = st.selectbox("Method", ["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS"], key="ana_method")
        url = st.text_input("URL", key="ana_url", placeholder="/search.php?q=' or 1=1--")
        user_agent = st.text_input("User-Agent", key="ana_user_agent", placeholder="Mozilla/5.0")
        body = st.text_area("Body", key="ana_body", placeholder="username=admin", height=120)
        submitted = st.form_submit_button("深度分析", type="primary")

    if submitted:
        with st.spinner("LLM 深度分析中（约 10-30 秒）..."):
            result = call_agent_api("/analyze/", {
                "method": method,
                "url": url,
                "user_agent": user_agent,
                "body": body,
            })
        if result and result.get("success"):
            st.markdown(result.get("analysis_report", ""))
            findings = result.get("key_findings", [])
            if findings:
                st.subheader("关键发现")
                for f in findings:
                    st.write(f"- {f}")
        else:
            st.error(f"分析失败：{(result or {}).get('detail', '未知错误')}")


# ───────────────────────── 面板 3：情报 ─────────────────────────
def render_intel_tab() -> None:
    st.subheader("情报面板")
    st.caption("检索威胁情报知识库（Milvus），获取 CVE / 攻击模式关联信息。")

    if not check_agent_service():
        agent_unavailable_hint()
        return

    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input("情报查询", key="intel_query", placeholder="SQL 注入参数注入 / XSS 存储型 / 目录穿越...")
    with col2:
        attack_type = st.selectbox(
            "类型过滤",
            [None, "sql_injection", "xss", "command_execution_or_rce",
             "file_inclusion_or_path_traversal", "header_or_protocol_attack"],
            format_func=lambda x: "全部类型" if x is None else x,
        )

    col_a, col_b = st.columns(2)
    with col_a:
        do_search = st.button("向量检索 TOP-K", use_container_width=True)
    with col_b:
        do_analyze = st.button("检索 + LLM 情报分析", use_container_width=True, type="primary")

    if do_search and query:
        with st.spinner("检索向量库..."):
            result = call_agent_api("/threat-intel/search", {"query": query, "attack_type": attack_type})
        if result and result.get("success"):
            results = result.get("results", [])
            if not results:
                st.info("未检索到相关威胁情报。")
            for r in results:
                with st.container(border=True):
                    st.markdown(f"**{r['title']}** `{r['source_id']}`")
                    st.caption(f"类型：`{r['type']}` · 相似度：{r['score']:.4f}")
                    st.write(r.get("content", ""))
        else:
            st.error("检索失败，请确认 Milvus 已启动（`docker-compose up -d milvus`）。")

    if do_analyze and query:
        with st.spinner("检索并生成 LLM 情报分析..."):
            result = call_agent_api("/threat-intel/analyze", {"query": query, "attack_type": attack_type})
        if result and result.get("success"):
            st.markdown(result.get("llm_summary", "（未生成总结）"))
        else:
            st.error(f"分析失败：{(result or {}).get('detail', '未知错误')}")


# ───────────────────────── 面板 4：报告 ─────────────────────────
def render_report_tab() -> None:
    st.subheader("报告面板")
    st.caption("一键执行全链路：检测 → 深度分析 → 威胁情报 → 结构化安全报告。")

    if not check_agent_service():
        agent_unavailable_hint()
        return

    with st.form("report_form"):
        method = st.selectbox("Method", ["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS"], key="rep_method")
        url = st.text_input("URL", key="rep_url", placeholder="/search.php?q=%27%20or%201%3D1--")
        body = st.text_area("Body", key="rep_body", placeholder="username=admin", height=100)
        submitted = st.form_submit_button("生成完整安全报告", type="primary")

    if submitted:
        with st.spinner("全链路执行中（检测 → 分析 → 情报 → 报告，约 20-60 秒）..."):
            result = call_agent_api("/report/pipeline/full-report", {
                "method": method,
                "url": url,
                "body": body,
            })
        if result and result.get("success"):
            report = result.get("report", "")
            st.markdown(report)
            with st.expander("结构化数据（JSON）"):
                st.json(result.get("data", {}))
        else:
            st.error(f"报告生成失败：{(result or {}).get('detail', '未知错误')}")


# ───────────────────────── 面板 5：溯源 ─────────────────────────
def render_investigate_tab() -> None:
    st.subheader("溯源面板")
    st.caption("交互式攻击溯源：五阶段状态机引导分析（概览 → 深入 → 技术 → 防御 → 报告）。")

    if not check_agent_service():
        agent_unavailable_hint()
        return

    if "investigate_session" not in st.session_state:
        st.session_state["investigate_session"] = None
    if "investigate_history" not in st.session_state:
        st.session_state["investigate_history"] = []
    if "investigate_stage" not in st.session_state:
        st.session_state["investigate_stage"] = 1

    col1, col2 = st.columns([2, 3])
    with col1:
        attacker_ip = st.text_input("攻击者 IP", key="inv_ip", placeholder="192.168.1.100")
        detection_input = st.text_area(
            "检测结果（JSON，可选）",
            key="inv_detection",
            placeholder='{"pred_name": "sql_injection", "confidence": 0.78}',
            height=150,
        )
        if st.button("新建会话", key="inv_new_session"):
            st.session_state["investigate_session"] = f"session-{abs(hash((attacker_ip, json.dumps(detection_input))))}"
            st.session_state["investigate_history"] = []
            st.session_state["investigate_stage"] = 1
            st.success(f"已新建会话：{st.session_state['investigate_session']}")

    with col2:
        st.caption(f"当前阶段：**{st.session_state['investigate_stage']}** / 5")
        stage_progress = {1: "概览", 2: "深入", 3: "技术", 4: "防御", 5: "报告"}
        st.progress((st.session_state["investigate_stage"] - 1) / 4,
                    text=f"阶段 {stage_progress.get(st.session_state['investigate_stage'], '')}")
        for role, content in st.session_state["investigate_history"][-8:]:
            if role == "user":
                st.markdown(f"**👤 你**：{content}")
            else:
                st.markdown(f"**🤖 Agent**：{content}")
                st.divider()

        message = st.text_input("输入消息", key="inv_message", placeholder="分析这个攻击事件")
        if st.button("发送", type="primary", key="inv_send"):
            if not st.session_state["investigate_session"]:
                st.warning("请先新建会话。")
            elif not message.strip():
                st.warning("请输入消息。")
            else:
                detection_result = None
                if detection_input.strip():
                    try:
                        detection_result = json.loads(detection_input)
                    except json.JSONDecodeError:
                        st.warning("检测结果 JSON 解析失败，已忽略。")
                with st.spinner("溯源分析中（约 5-15 秒）..."):
                    result = call_agent_api("/investigate/chat", {
                        "session_id": st.session_state["investigate_session"],
                        "message": message,
                        "attacker_ip": attacker_ip or "unknown",
                        "detection_result": detection_result or {},
                    })
                if result and result.get("success"):
                    st.session_state["investigate_history"].append(("user", message))
                    st.session_state["investigate_history"].append(("agent", result.get("message", "")))
                    st.session_state["investigate_stage"] = result.get("stage", 1)
                    st.rerun()
                else:
                    st.error(f"溯源失败：{(result or {}).get('detail', '未知错误')}")


# ───────────────────────── 侧边栏 ─────────────────────────
def render_dataset_sidebar() -> None:
    summary = load_project_summary()
    labels = load_label_summary()

    st.sidebar.title("项目概览")
    agent_online = check_agent_service()
    st.sidebar.metric("Agent 服务", "🟢 在线" if agent_online else "🔴 离线",
                      help="FastAPI 是否运行于 :8000")
    if summary:
        st.sidebar.metric("训练集", str(summary.get("train_size", 0)))
        st.sidebar.metric("验证集", str(summary.get("valid_size", 0)))
        st.sidebar.metric("测试集", str(summary.get("test_size", 0)))
    else:
        st.sidebar.info("未找到数据统计文件。")

    st.sidebar.markdown("---")
    st.sidebar.subheader("标签说明")
    if labels:
        for item in labels:
            name = item["name"]
            st.sidebar.write(f"`{item['label']}` · `{name}`")
            st.sidebar.caption(LABEL_DESCRIPTIONS.get(name, ""))
    else:
        st.sidebar.info("当前无法读取标签配置。")


# ───────────────────────── 主页面 ─────────────────────────
render_dataset_sidebar()

st.title("🛡️ Web 攻击检测与分类系统")
st.caption("v2.0：AI Agent 驱动的安全分析平台（检测 + 分析 + 情报 + 报告 + 溯源）")

if not check_agent_service():
    st.warning(
        "⚠️ Agent 服务（FastAPI）未运行。检测面板的 RF / BERT 模式仍可独立使用；"
        "融合检测与分析 / 情报 / 报告 / 溯源面板需要先启动：`python -m uvicorn main:app --reload`"
    )

tab_det, tab_ana, tab_intel, tab_rep, tab_inv = st.tabs(
    ["🔍 检测面板", "🧠 分析面板", "📡 情报面板", "📄 报告面板", "🕵️ 溯源对话"]
)

with tab_det:
    render_detection_tab()
with tab_ana:
    render_analyze_tab()
with tab_intel:
    render_intel_tab()
with tab_rep:
    render_report_tab()
with tab_inv:
    render_investigate_tab()
