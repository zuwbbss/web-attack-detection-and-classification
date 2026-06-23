from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from predict_fun import predict

BASE_DIR = Path(__file__).resolve().parent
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


st.set_page_config(
    page_title="Web 攻击检测与分类系统",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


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
        render_metric_card("模型", result["model_type"].upper())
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


def render_dataset_sidebar() -> None:
    summary = load_project_summary()
    labels = load_label_summary()

    st.sidebar.title("项目概览")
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


render_dataset_sidebar()

st.title("🛡️ Web 攻击检测与分类系统")
st.caption("输入一条 HTTP 请求特征，系统会基于已训练模型完成攻击检测与分类。")

summary = load_project_summary()
hero1, hero2, hero3, hero4 = st.columns(4)
with hero1:
    render_metric_card("任务类型", "多分类")
with hero2:
    render_metric_card("默认模型", "RF")
with hero3:
    render_metric_card("标签数量", str(len(load_label_summary())))
with hero4:
    render_metric_card("数据状态", "已预处理" if summary else "待检查")

left_col, right_col = st.columns([1.2, 1])

with left_col:
    st.subheader("请求输入")
    input_mode = st.radio("输入方式", ["结构化字段", "原始文本"], horizontal=True)
    model_type = st.selectbox("选择模型", ["rf", "bert"], format_func=lambda value: value.upper())

    if st.button("填充示例请求", use_container_width=True):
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
                "- 结构化字段模式适合手工录入请求样本。",
                "- 原始文本模式适合直接粘贴预处理后的统一格式。",
            ]
        )
    )
    if summary:
        st.subheader("数据集分布")
        st.json(summary, expanded=False)

if submit:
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
