"""Detection Agent — LangGraph 状态图"""
from langgraph.graph import StateGraph, START, END
from agents.detection.state import DetectionState
from agents.detection.nodes import (
    extract_features_node, rf_predict_node, bert_predict_node, ensemble_node,
)


def build_detection_graph():
    builder = StateGraph(DetectionState)

    builder.add_node("extract_features", extract_features_node)
    builder.add_node("rf_predict", rf_predict_node)
    builder.add_node("bert_predict", bert_predict_node)
    builder.add_node("ensemble", ensemble_node)

    builder.add_edge(START, "extract_features")
    # extract → rf 和 bert 并行
    builder.add_edge("extract_features", "rf_predict")
    builder.add_edge("extract_features", "bert_predict")
    # rf + bert → ensemble
    builder.add_edge("rf_predict", "ensemble")
    builder.add_edge("bert_predict", "ensemble")
    builder.add_edge("ensemble", END)

    return builder.compile()
