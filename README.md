# Web Attack Detection and Classification

## 项目简介

本项目基于Web攻击检测与分类数据集，完成一个面向课程设计的小型文本分类系统。项目将HTTP请求中的`method`、`url`、`user_agent`、`refer`、`body`等字段统一转换为文本输入，并分别使用传统机器学习模型和BERT模型完成攻击检测与分类任务。

当前项目保留了课程设计中最核心的技术链路：

- 数据预处理与统一输入格式构建
- `TF-IDF + RandomForest` 基线模型训练与预测
- `BERT` 文本分类模型训练与预测
- 评估结果汇总、分类报告与混淆矩阵生成

---

## 项目目标

1. 将原始Web请求数据处理为统一的文本分类输入
2. 构建传统机器学习基线模型
3. 构建BERT主模型
4. 对两类模型的效果进行对比分析
5. 输出可用于课程设计答辩的实验结果文件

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
├── data/
│   ├── train/
│   ├── test/
│   ├── train.json
│   ├── valid.json
│   ├── test.json
│   └── submit_example.csv
├── outputs/
│   ├── data/
│   ├── rf/
│   ├── bert/
│   └── report/
├── data_preprocess.py
├── rf_model.py
├── rf_predict.py
├── bert_model.py
├── bert_predict.py
├── evaluate.py
├── report.md
├── 四人协作项目说明书.md
└── README.md
```

---

## 环境依赖

建议使用 Python 3.9 及以上版本。

### 1. 基础依赖

```bash
pip install numpy scikit-learn matplotlib
```

### 2. BERT 相关依赖

```bash
pip install torch transformers
```

如果只运行数据预处理、RF模型和评估脚本，不安装 `torch` 和 `transformers` 也可以。

---

## 运行流程

建议按以下顺序运行。

### 第一步：数据预处理

```bash
python data_preprocess.py
```

运行后会在 `outputs/data/` 下生成：

- `train_processed.json`
- `valid_processed.json`
- `test_processed.json`
- `label_config.json`
- `dataset_stats.json`

### 第二步：训练RF基线模型

```bash
python rf_model.py
```

运行后会在 `outputs/rf/` 下生成：

- `rf_model.pkl`
- `valid_pred_rf.csv`
- `rf_metrics.json`

### 第三步：RF测试集预测

```bash
python rf_predict.py
```

运行后会生成：

- `outputs/rf/test_pred_rf.csv`

### 第四步：训练BERT模型

```bash
python bert_model.py
```

默认使用：

- 预训练模型：`bert-base-chinese`
- 最大长度：`256`
- 批大小：`16`
- 训练轮数：`3`

运行后会在 `outputs/bert/` 下生成：

- `best_model/`
- `valid_pred_bert.csv`
- `bert_metrics.json`

### 第五步：BERT测试集预测

```bash
python bert_predict.py
```

运行后会生成：

- `outputs/bert/test_pred_bert.csv`

### 第六步：结果评估与汇总

```bash
python evaluate.py
```

运行后会在 `outputs/report/` 下生成：

- `final_metrics_compare.csv`
- `classification_report_rf.txt`
- `classification_report_bert.txt`（若BERT结果存在）
- `confusion_matrix_rf.png`
- `confusion_matrix_bert.png`（若BERT结果存在）

同时会更新项目根目录下的：

- `report.md`

---

## 脚本说明

### `data_preprocess.py`

负责读取原始数据或现有 `json` 数据，输出统一格式的数据文件，供后续模型直接读取。

### `rf_model.py`

负责训练 `TF-IDF + RandomForest` 基线模型，并在验证集上输出预测结果与评估指标。

### `rf_predict.py`

负责使用训练好的RF模型对测试集进行预测。

### `bert_model.py`

负责训练BERT文本分类模型，并保存最优模型、验证集预测结果和评估指标。

### `bert_predict.py`

负责使用训练好的BERT模型对测试集进行预测。

### `evaluate.py`

负责汇总RF与BERT结果，生成分类报告、混淆矩阵和总览对比文件。

---

## 输出文件格式

### 1. 预处理后的训练/验证数据

```json
{"id": 1, "text": "METHOD=[GET] URL=[/index.php?id=1] UA=[Mozilla/5.0] REFER=[] BODY=[]", "label": 0}
```

### 2. 预处理后的测试数据

```json
{"id": 10001, "text": "METHOD=[POST] URL=[/login] UA=[curl/7.0] REFER=[] BODY=[username=admin]"}
```

### 3. 验证集预测结果

```csv
id,true_label,pred_label
1,0,0
2,5,5
3,1,2
```

### 4. 测试集预测结果

```csv
id,pred_label
10001,0
10002,3
10003,1
```

### 5. 指标文件

```json
{
  "model_name": "tfidf_random_forest",
  "accuracy": 0.975166,
  "macro_f1": 0.922228,
  "weighted_f1": 0.974772,
  "precision": 0.935786,
  "recall": 0.910797
}
```

---

## 当前完成情况

目前项目已完成以下内容：

- 已完成数据预处理脚本
- 已完成RF模型训练与测试预测脚本
- 已完成BERT模型训练与测试预测脚本
- 已完成评估与结果汇总脚本
- 已完成分阶段Git提交与Gitee推送

当前已实际验证通过的部分：

- `data_preprocess.py`
- `rf_model.py`
- `rf_predict.py`
- `evaluate.py`

说明：

- `bert_model.py` 与 `bert_predict.py` 已编写完成
- 若本地未安装 `torch` / `transformers` 或未下载预训练模型，则需要先准备环境后再运行

---

## 四人协作建议

若按四位同学协作完成，推荐分工如下：

- 成员A：`data_preprocess.py`
- 成员B：`rf_model.py`、`rf_predict.py`
- 成员C：`bert_model.py`、`bert_predict.py`
- 成员D：`evaluate.py`、`report.md`

详细协作说明见：`四人协作项目说明书.md`

---

## 后续可扩展方向

1. 增加 `FastText` 作为轻量级对比模型
2. 增加类别不平衡处理策略
3. 引入更适合安全文本的预训练模型
4. 增加推理接口或简单Web展示页面
5. 将模型结果封装为可提交格式文件

---

## 说明

本项目面向课程设计与教学实验场景，重点在于完成完整、清晰、可复现的攻击分类流程，而不是构建工业级在线检测系统。代码实现优先考虑结构清晰、接口统一和便于团队协作。