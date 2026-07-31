# Agent 化升级 · 实施进度

> 基于 [agent_upgrade_plan.md](agent_upgrade_plan.md) 的分步实施记录。
> 更新日期：2026-07-31

---

## 实施状态总览

| Phase | 主题 | 状态 | Commit |
|:-----:|------|:----:|:------:|
| P0 | 基础设施与项目骨架 | ✅ 完成 | `b6f99f1`, `51b3977`, `91915a6` |
| P1 | Detection Agent 多模型集成检测 | ✅ 完成 | `be1d147` |
| P2 | Analyze Agent LLM 攻击深度分析 | ✅ 完成 | `6c43fe2` |
| P3 | Threat Intel Agent 威胁情报 RAG | ✅ 完成 | `30a9dae` |
| P4 | Report Agent 安全报告生成 | ✅ 完成 | `03c12c7` |
| P5 | Investigate Agent 交互式攻击溯源 | ✅ 完成 | `e191039` |
| 前端 | Streamlit 五面板集成（含 ensemble 选项） | ✅ 完成 | `e528186` |
| 收尾 | .gitignore 补充 `.env` 保护 | ✅ 完成 | — |

**当前状态：v2.0 全部 5 个 Agent 代码已落地，代码级验证通过，前端已集成。**

---

## 端到端实测结果

### 环境
- Python 3.12.12（Miniconda）
- torch 2.12.1+cpu / transformers 4.57.6
- fastapi 0.135.3 / langchain 1.2.13 / langgraph（新版本）

### ✅ Detection Agent — 实测通过

SQL 注入样本：`GET /search.php?q=%27%20or%201%3D1--`

```
content: 检测完成：sql_injection（置信度：78.60%）
pred_name: sql_injection
confidence: 0.786
rule_adjusted: True
signals: {path: /search.php, has_sqli: True, query_pairs: [('q', "' or 1=1--")]}
top3: sql_injection 0.786 / file_inclusion 0.100 / normal 0.066
```

LangGraph 流程 `特征提取 → RF∥BERT 并行 → 加权融合 → 规则调整` 完整跑通。

### ✅ Report Agent — 实测通过

基于上述检测结果生成报告：
- `severity: 高危`（sql_injection 映射）
- `risk_score: 0.7074`（0.786 × 0.9）
- Markdown 报告按模板完整输出

### ⏸ 待环境验证的 Agent

| Agent | 依赖 | 说明 |
|-------|------|------|
| Analyze | LLM API Key | 需配置 `.env` 的 `LLM_API_KEY` |
| Threat Intel | Docker + Milvus | 需启动 `docker-compose up -d milvus` 并灌入种子数据 |
| Investigate | LLM API Key | 依赖 Analyze 报告作为上下文 |

---

## 与原计划的偏差（均为修复性改进）

| # | 原计划 | 实际实现 | 原因 |
|:-:|--------|---------|------|
| 1 | Orchestrator.pipeline 串联全链路 | 改为手动链式调用（见 `api/v1/report.py`） | 各 Agent payload 结构不同（Detection 输出扁平字段，Analyze 期望嵌套 `detection_result`），通用 pipeline 会丢数据 |
| 2 | Investigate 单次调用自动跑完 1→5 阶段 | 每次调用推进一个阶段，`thread_id=session_id` 持久化 | 保证真正交互性，用户可在阶段间补充信息 |
| 3 | Investigate 的 `_route_next` 返回 `stage{current+1}` 会跳级 | 改为 `transition → END`，阶段由 checkpointer 递增 | 修复阶段跳级 bug |
| 4 | `InvestiateRequest`（拼写错误） | `InvestigateRequest` | 修正 typo |
| 5 | seed_from_jsonl | seed_from_json | 种子数据文件为 JSON 数组格式 |

---

## 快速启动指南

```bash
# 1. 安装 Agent 依赖
pip install -r requirements-agent.txt

# 2. 配置 LLM（Analyze/Investigate 需要）
cp .env.example .env
# 编辑 .env 填入 LLM_API_KEY

# 3. 启动 Milvus（Threat Intel 需要）
docker-compose up -d milvus

# 4. 启动 FastAPI
python -m uvicorn main:app --reload

# 5. 回归测试原有服务
python api.py          # Flask :5000
streamlit run app.py   # Streamlit :8501
```

### API 一览（FastAPI :8000）

```
GET  /health                                    健康检查
POST /api/v1/detection/                         检测（ensemble/rf/bert）
POST /api/v1/detection/rf                       仅 RF 检测
POST /api/v1/detection/bert                     仅 BERT 检测
POST /api/v1/analyze/                           LLM 攻击深度分析
POST /api/v1/threat-intel/search                Milvus 情报检索
POST /api/v1/threat-intel/analyze               情报 LLM 分析
POST /api/v1/report/                            生成安全报告
POST /api/v1/report/pipeline/full-report        全链路：检测→分析→情报→报告
POST /api/v1/investigate/chat                   交互式溯源对话
```
