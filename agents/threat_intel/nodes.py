"""Threat Intel Agent 节点函数"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from agent_core.logger import get_logger
from agent_core.llm_factory import LLMFactory
from knowledge_base.vector_store import search
from agents.threat_intel.prompts import INTEL_SUMMARY_PROMPT
from langchain_core.messages import SystemMessage, HumanMessage

logger = get_logger(__name__)


async def search_node(state: dict) -> dict:
    """检索威胁情报"""
    query = state.get("query", "")
    attack_type = state.get("attack_type")

    if not query:
        detection = state.get("detection_result", {})
        query = f"{detection.get('pred_name', '')} {detection.get('text', '')}"

    results = search(query, top_k=5, attack_type=attack_type)
    logger.info("threat_intel.searched", query_len=len(query), results=len(results))
    return {"intel_results": results}


async def summarize_node(state: dict) -> dict:
    """LLM 总结情报检索结果"""
    results = state.get("intel_results", [])
    if not results:
        return {"llm_summary": "未检索到相关威胁情报。"}

    context = "\n\n".join([
        f"【{r['source_id']}】{r['title']}\n{r['content']}\n相似度：{r['score']:.4f}"
        for r in results
    ])

    prompt = INTEL_SUMMARY_PROMPT.format(query=state.get("query", ""), intel_context=context)
    llm = LLMFactory.get_llm("threat_intel")
    response = await llm.ainvoke([
        SystemMessage(content="你是一个威胁情报分析师。"),
        HumanMessage(content=prompt),
    ])
    summary = response.content if hasattr(response, "content") else str(response)
    return {"llm_summary": summary}
