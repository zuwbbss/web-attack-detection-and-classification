from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Optional

from sklearn.metrics import classification_report, confusion_matrix

try:
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None

BASE_DIR = Path(__file__).resolve().parent


def load_label_config(path: Path) -> dict[int, str]:
    with path.open("r", encoding="utf-8") as file:
        raw_config = json.load(file)
    return {int(key): value for key, value in raw_config.items()}


def load_metrics(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_prediction_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def save_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        file.write(content)


def save_compare_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["model", "accuracy", "macro_f1", "weighted_f1", "precision", "recall"]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_confusion_matrix(matrix, labels: list[str], output_path: Path, title: str) -> None:
    if plt is None:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    axis.figure.colorbar(image, ax=axis)
    axis.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        title=title,
        ylabel="True Label",
        xlabel="Predicted Label",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    threshold = matrix.max() / 2 if matrix.size else 0
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            axis.text(
                column_index,
                row_index,
                format(matrix[row_index, column_index], "d"),
                ha="center",
                va="center",
                color="white" if matrix[row_index, column_index] > threshold else "black",
            )

    figure.tight_layout()
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def build_report_rows(metrics_map: dict[str, dict]) -> list[dict]:
    rows: list[dict] = []
    for model_name, metrics in metrics_map.items():
        rows.append(
            {
                "model": model_name,
                "accuracy": metrics.get("accuracy", 0.0),
                "macro_f1": metrics.get("macro_f1", 0.0),
                "weighted_f1": metrics.get("weighted_f1", 0.0),
                "precision": metrics.get("precision", 0.0),
                "recall": metrics.get("recall", 0.0),
            }
        )
    return rows


def evaluate_single_model(
    prediction_path: Path,
    metrics_path: Path,
    label_config: dict[int, str],
    report_dir: Path,
    report_prefix: str,
) -> Optional[dict]:
    if not prediction_path.exists() or not metrics_path.exists():
        return None

    prediction_rows = load_prediction_csv(prediction_path)
    true_labels = [int(row["true_label"]) for row in prediction_rows]
    pred_labels = [int(row["pred_label"]) for row in prediction_rows]
    label_ids = sorted(label_config)
    label_names = [label_config[label_id] for label_id in label_ids]

    report_text = classification_report(
        true_labels,
        pred_labels,
        labels=label_ids,
        target_names=label_names,
        digits=4,
        zero_division=0,
    )
    save_text(report_dir / f"classification_report_{report_prefix}.txt", report_text)

    matrix = confusion_matrix(true_labels, pred_labels, labels=label_ids)
    plot_confusion_matrix(
        matrix,
        label_names,
        report_dir / f"confusion_matrix_{report_prefix}.png",
        title=f"{report_prefix.upper()} Confusion Matrix",
    )

    return load_metrics(metrics_path)


def write_markdown_summary(path: Path, metrics_map: dict[str, dict]) -> None:
    lines = ["# 实验结果汇总", "", "## 指标对比", "", "| 模型 | Accuracy | Macro F1 | Weighted F1 | Precision | Recall |", "| --- | --- | --- | --- | --- | --- |"]
    for model_name, metrics in metrics_map.items():
        lines.append(
            f"| {model_name} | {metrics.get('accuracy', 0.0)} | {metrics.get('macro_f1', 0.0)} | {metrics.get('weighted_f1', 0.0)} | {metrics.get('precision', 0.0)} | {metrics.get('recall', 0.0)} |"
        )
    lines.extend(["", "## 说明", "", "- 该文件由 `evaluate.py` 自动生成。", "- 若 BERT 结果缺失，说明当前阶段尚未完成 BERT 训练。"])
    save_text(path, "\n".join(lines) + "\n")


def evaluate_all(data_dir: Path, rf_dir: Path, bert_dir: Path, report_dir: Path) -> None:
    label_config = load_label_config(data_dir / "label_config.json")
    metrics_map: dict[str, dict] = {}

    rf_metrics = evaluate_single_model(
        prediction_path=rf_dir / "valid_pred_rf.csv",
        metrics_path=rf_dir / "rf_metrics.json",
        label_config=label_config,
        report_dir=report_dir,
        report_prefix="rf",
    )
    if rf_metrics is not None:
        metrics_map["rf"] = rf_metrics

    bert_metrics = evaluate_single_model(
        prediction_path=bert_dir / "valid_pred_bert.csv",
        metrics_path=bert_dir / "bert_metrics.json",
        label_config=label_config,
        report_dir=report_dir,
        report_prefix="bert",
    )
    if bert_metrics is not None:
        metrics_map["bert"] = bert_metrics

    if not metrics_map:
        raise FileNotFoundError("未找到可评估的模型结果文件")

    save_compare_csv(report_dir / "final_metrics_compare.csv", build_report_rows(metrics_map))
    write_markdown_summary(BASE_DIR / "report.md", metrics_map)

    print(f"已生成评估文件目录: {report_dir}")
    print(f"已更新汇总报告: {BASE_DIR / 'report.md'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="汇总 RF 与 BERT 的验证结果")
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "outputs" / "data", help="预处理数据目录")
    parser.add_argument("--rf-dir", type=Path, default=BASE_DIR / "outputs" / "rf", help="RF 输出目录")
    parser.add_argument("--bert-dir", type=Path, default=BASE_DIR / "outputs" / "bert", help="BERT 输出目录")
    parser.add_argument("--report-dir", type=Path, default=BASE_DIR / "outputs" / "report", help="评估结果目录")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_all(args.data_dir, args.rf_dir, args.bert_dir, args.report_dir)


if __name__ == "__main__":
    main()
