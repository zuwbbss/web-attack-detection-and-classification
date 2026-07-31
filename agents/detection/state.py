"""Detection Agent 状态定义"""
from typing import Annotated, Optional
from typing_extensions import TypedDict


class DetectionState(TypedDict):
    """检测 Agent 的状态"""

    # ── 输入 ──
    raw_request: dict                  # 原始 HTTP 请求字段
    model_type: str                    # "rf" / "bert" / "ensemble"

    # ── 特征工程中间结果 ──
    request_data: dict                 # 标准化后的请求数据
    text: str                          # 统一文本格式
    signals: dict                      # 规则信号（SQLi/XSS/RCE 等标记）

    # ── 各模型结果 ──
    rf_result: Optional[dict]          # RF 预测结果
    bert_result: Optional[dict]        # BERT 预测结果

    # ── 融合结果 ──
    ensemble_result: Optional[dict]    # 融合后的最终结果
    pred_label: Optional[int]          # 最终预测标签编号
    pred_name: Optional[str]           # 最终预测标签名
    confidence: Optional[float]        # 置信度
    class_probabilities: list          # 各类概率分布
    rule_adjusted: bool                # 是否经规则调整

    # ── 控制标记 ──
    fallback_used: bool                # 是否触发降级
    error_msg: Optional[str]           # 错误信息
