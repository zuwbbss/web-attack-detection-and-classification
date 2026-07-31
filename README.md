# Web Attack Detection and Classification

## 项目简介

本项目基于 Web 攻击检测与分类数据集，构建一套 **面向课程设计的 Web 攻击检测与分类系统**。项目将 HTTP 请求中的 `method`、`url`、`user_agent`、`refer`、`body` 等字段统一转换为文本输入，使用传统机器学习模型（RF）与深度学习模型（BERT）完成攻击检测与分类任务，并在此基础上升级为 **AI Agent 驱动的安全分析平台**。

系统分两代演进：

| 版本 | 能力 | 技术栈 |
|:----:|------|--------|
| **v1.0** | 攻击检测与分类 | TF-IDF + RandomForest / BERT / Flask + Streamlit |
| **v2.0** | 检测 + 分析 + 情报 + 报告 + 溯源 | 多 Agent 编排 + LLM + RAG / FastAPI + LangGraph |

---

## 项目目标

1. 将原始 Web 请求数据处理为统一的文本分类输入
2. 构建传统机器学习基线模型（RF）
3. 构建 BERT 主模型
4. 对两类模型的效果进行对比分析
5. 输出可用于课程设计答辩的实验结果文件
6. 基于多 Agent 架构，提供攻击深度分析、威胁情报关联、安全报告生成与交互式溯源能力

---

## 架构总览（v2.0）

```
┌──────────────────────────────────────────────────────────────┐
│                    Frontend (Streamlit)                       │
│       检测面板 / 分析面板 / 情报面板 / 报告面板 / 溯源对话      │
└──────────────────────────┬───────────────────────────────────┘
                           │
┌──────────────────────────┴───────────────────────────────────┐
│                      API Layer (FastAPI :8000)                │
│   /detection  /analyze  /threat-intel  /report  /investigate  │
└──────────────────────────┬───────────────────────────────────┘
                           │
┌──────────────────────────┴───────────────────────────────────┐
│                 Orchestrator 编排层（意图路由+串联）           │
└───┬────────┬────────┬────────┬────────┬──────────────────────┘
    │        │        │        │        │
┌───┴──┐ ┌───┴──┐ ┌───┴──┐ ┌───┴──┐ ┌───┴──┐
│Detection│Analyze│Threat │Report │Investigate│
│  Agent  │ Agent │Intel  │ Agent │   Agent   │
│多模型融合│LLM解释 │ RAG检索│结构化报告│状态机对话│
└───┬────┘ └──────┘ └──┬───┘ └──────┘ └───┬───┘
    │                   │                  │
┌───┴───────┐      ┌────┴─────┐       ┌───┴────┐
│ RF + BERT │      │ Milvus   │       │ Memory │
│ 加权融合   │      │ 向量库    │       │ 攻击者画像│
└───────────┘      └──────────┘       └────────┘
```

五个 Agent 由 `agent_core/orchestrator.py` 统一注册与编排，可通过 `/api/v1/report/pipeline/full-report` 实现「检测 → 分析 → 情报 → 报告」全链路串联。

---

## 数据说明

项目中的原始数据位于 `data/` 目录，主要包含：

- `data/train/*.csv`：原始训练数据，包含标签
- `data/test/test.csv`：原始测试数据
- `data/train.json`：预处理后的训练集文本数据
- `data/valid.json`：预处理后的验证集文本数据
- `data/test.json`：预处理后的测试集文本数据
- `data/submit_example.csv`：提交格式示例

原始字段主要包括：

- `id`
- `method`
- `user_agent`
- `url`
- `refer`
- `body`
- `label` / `lable`

项目会将这些字段拼接为统一文本格式，例如：

```text
METHOD=[GET] URL=[/index.php?id=1] UA=[Mozilla/5.0] REFER=[http://test.com] BODY=[]
```

---

## 项目结构

```text
Web_Attack_Detection_and_Classification/
├── agent_core/              # ★ Agent 核心基础设施
│   ├── config.py            #   配置中心（.env）
│   ├── logger.py            #   结构化日志
│   ├── exceptions.py        #   统一异常体系
│   ├── retry.py             #   重试降级（三层兜底）
│   ├── llm_factory.py       #   LLM 工厂（OpenAI 兼容）
│   ├── memory.py            #   攻击者画像记忆
│   └── orchestrator.py      #   编排层（路由+串联Pipeline）
│
├── agents/                  # ★ 五个安全 Agent
│   ├── detection/           #   多模型集成检测（RF+BERT 融合）
│   ├── analyze/             #   LLM 攻击深度分析
│   ├── threat_intel/        #   威胁情报 RAG 检索
│   ├── report/              #   结构化安全报告
│   └── investigate/         #   交互式攻击溯源（状态机）
│
├── api/                     # ★ FastAPI 接口层
│   ├── router.py            #   路由聚合
│   └── v1/                  #   v1 版本接口
│
├── knowledge_base/          # ★ 威胁情报知识库
│   ├── embedder.py          #   嵌入模型封装
│   ├── vector_store.py      #   Milvus 向量库
│   └── data/                #   种子数据（CVE + 攻击模式）
│
├── data/                    # 已有：原始数据
├── outputs/                 # 已有：训练产出
│   ├── rf/                  #   RF 模型与预测
│   ├── bert/                #   BERT 模型与预测
│   └── report/              #   评估报告
│
├── main.py                  # ★ Agent API 入口（FastAPI :8000）
├── api.py                   # 已有：Flask 兼容接口（:5000）
├── app.py                   # 已有：Streamlit 前端（:8501）
├── predict_fun.py           # 已有：检测预测核心函数
├── data_preprocess.py       # 已有：数据预处理
├── rf_model.py              # 已有：RF 训练
├── bert_model.py            # 已有：BERT 训练
├── evaluate.py              # 已有：结果评估
│
├── requirements-agent.txt   # ★ Agent 额外依赖
├── docker-compose.yml       # ★ Milvus 向量库服务
├── .env.example             # ★ 环境变量模板
├── docs/                    # ★ 升级方案与进度文档
└── README.md
```

---

## 环境依赖

建议使用 Python 3.10+。

### 1. 基础依赖

```bash
pip install numpy scikit-learn matplotlib
```

### 2. BERT 相关依赖

```bash
pip install torch transformers
```

### 3. Agent 额外依赖

```bash
pip install -r requirements-agent.txt
```

包含 FastAPI、LangChain、LangGraph、pymilvus、sentence-transformers、pydantic-settings 等。

### 4. 环境变量

```bash
cp .env.example .env
```

在 `.env` 中填入 `LLM_API_KEY`（支持 DeepSeek / OpenAI 等兼容接口）。

---

## 运行流程

### v1.0：模型训练与评估

#### 第一步：数据预处理

```bash
python data_preprocess.py
```

#### 第二步：训练 RF 基线模型

```bash
python rf_model.py
```

#### 第三步：RF 测试集预测

```bash
python rf_predict.py
```

#### 第四步：训练 BERT 模型

```bash
python bert_model.py
```

默认使用 `bert-base-chinese`，最大长度 256，批大小 16，训练 3 轮。

#### 第五步：BERT 测试集预测

```bash
python bert_predict.py
```

#### 第六步：结果评估与汇总

```bash
python evaluate.py
```

### v2.0：启动 Agent 服务

#### 启动 Milvus（Threat Intel Agent 需要）

```bash
docker-compose up -d milvus
```

#### 启动 FastAPI（Agent API）

```bash
python -m uvicorn main:app --reload
```

验证：`curl http://localhost:8000/health`

#### 启动 Streamlit 前端（五面板界面）

```bash
streamlit run app.py     # Streamlit :8501
```

前端包含五个标签页：检测面板 / 分析面板 / 情报面板 / 报告面板 / 溯源对话。

#### 启动原有 Flask 接口（可选，兼容并存）

```bash
python api.py            # Flask :5000
```

---

## API 一览（v2.0）

FastAPI 服务运行于 `:8000`，所有接口带 `/api/v1` 前缀：

| 方法 | 路径 | 说明 |
|:----:|------|------|
| GET | `/health` | 健康检查 |
| POST | `/detection/` | 攻击检测（ensemble / rf / bert） |
| POST | `/detection/rf` | 仅 RF 检测 |
| POST | `/detection/bert` | 仅 BERT 检测 |
| POST | `/analyze/` | LLM 攻击深度分析 |
| POST | `/threat-intel/search` | Milvus 威胁情报检索 |
| POST | `/threat-intel/analyze` | 情报 LLM 分析 |
| POST | `/report/` | 生成结构化安全报告 |
| POST | `/report/pipeline/full-report` | 全链路：检测→分析→情报→报告 |
| POST | `/investigate/chat` | 交互式攻击溯源对话 |

示例（SQL 注入检测）：

```bash
curl -X POST http://localhost:8000/api/v1/detection/ \
  -H "Content-Type: application/json" \
  -d '{"method":"GET","url":"/search.php?q=%27%20or%201%3D1--","model_type":"ensemble"}'
```

---

## 前端面板（Streamlit）

启动 `streamlit run app.py` 后，界面以五个标签页呈现，与五个 Agent 一一对应：

| 面板 | 功能 | 说明 |
|------|------|------|
| 🔍 **检测面板** | 攻击检测与分类 | RF / BERT 独立推理 + RF+BERT 融合模式；RF/BERT 进程内执行，融合走 Agent API |
| 🧠 **分析面板** | LLM 攻击深度分析 | 输出攻击原理、Payload 解析、受影响参数、修复建议 |
| 📡 **情报面板** | 威胁情报检索 | Milvus 向量检索 TOP-K + LLM 情报关联分析，支持类型过滤 |
| 📄 **报告面板** | 全链路安全报告 | 一键执行检测→分析→情报→报告，输出 Markdown + JSON |
| 🕵️ **溯源对话** | 交互式攻击溯源 | 五阶段状态机引导分析，按会话维护对话历史与阶段进度 |

设计特点：

- **优雅降级**：未安装 Agent 依赖或 FastAPI 未启动时，RF/BERT 基础检测仍可独立使用，Agent 面板给出启动提示
- **在线状态**：侧边栏实时显示 Agent 服务（FastAPI）在线状态
- **会话管理**：溯源面板支持新建会话，对话历史与阶段进度持久保存在页面会话中

---

## 模块说明

### Agent 核心（agent_core/）

- **orchestrator.py**：编排层，负责 Agent 注册、意图路由与串联 Pipeline
- **llm_factory.py**：LLM 工厂，统一大模型调用入口，支持 OpenAI 兼容接口
- **retry.py**：三层兜底（重试 → Agent 降级 → 系统保底）
- **memory.py**：攻击者画像记忆，维护攻击事件的上下文
- **config.py / logger.py / exceptions.py**：配置中心、结构化日志、统一异常

### 安全 Agent（agents/）

| Agent | 职责 | 技术 |
|-------|------|------|
| **Detection** | 多模型集成检测 | LangGraph 状态图，RF + BERT 加权融合 + 规则调整 |
| **Analyze** | LLM 攻击深度分析 | Prompt 工程，输出攻击原理/Payload 解析/修复建议 |
| **Threat Intel** | 威胁情报检索 | Milvus 向量库 + 嵌入模型 RAG |
| **Report** | 结构化安全报告 | 模板聚合检测/分析/情报，输出 Markdown + JSON |
| **Investigate** | 交互式溯源 | 5 阶段状态机，按 session 持久化对话 |

### v1.0 脚本

- **data_preprocess.py**：读取原始数据，输出统一格式数据文件
- **rf_model.py / rf_predict.py**：RF 模型训练与测试集预测
- **bert_model.py / bert_predict.py**：BERT 模型训练与测试集预测
- **evaluate.py**：汇总 RF 与 BERT 结果，生成分类报告与混淆矩阵
- **predict_fun.py**：检测预测核心函数，供 v1.0 接口与 Detection Agent 复用

---

## 当前完成情况

### v1.0 — 已全部验证通过

- ✅ 数据预处理脚本
- ✅ RF 模型训练与测试预测
- ✅ BERT 模型训练与测试预测
- ✅ 评估与结果汇总脚本
- ✅ 分阶段 Git 提交与 Gitee 推送

### v2.0 — 已实施并代码级验证

- ✅ agent_core 基础设施（7 模块，导入验证通过）
- ✅ Detection Agent（端到端实测通过：SQL 注入样本 78.60% 置信度）
- ✅ Analyze Agent（导入验证通过，运行需 LLM_API_KEY）
- ✅ Threat Intel Agent（导入验证通过，运行需 Milvus）
- ✅ Report Agent（端到端实测通过：生成高危报告）
- ✅ Investigate Agent（导入验证通过，运行需 LLM_API_KEY）
- ✅ 全链路 Pipeline（检测→分析→情报→报告）
- ✅ Streamlit 五面板前端集成（检测/分析/情报/报告/溯源）

详细实施记录见：`docs/agent_upgrade_progress.md`；升级方案见：`docs/agent_upgrade_plan.md`。

---

## 后续可扩展方向

1. **威胁情报扩展**：接入公开 CVE 数据源，丰富知识库种子数据
2. **记忆持久化**：将攻击者画像从内存存储升级为数据库（PostgreSQL/Redis）
3. **多模型对比**：增加 FastText、图神经网络等作为检测模型
4. **流式输出**：Analyze / Investigate 支持 SSE 流式响应
5. **类不平衡处理**：针对攻击样本不均衡引入采样策略

---

## 说明

本项目面向课程设计与教学实验场景，重点在于完成完整、清晰、可复现的攻击分类流程，并演示 AI Agent 架构在安全分析中的应用。代码实现优先考虑结构清晰、接口统一和便于团队协作。
