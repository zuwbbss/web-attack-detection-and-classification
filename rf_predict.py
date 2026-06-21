from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def load_json_lines(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def predict(model_path: Path, data_path: Path, output_path: Path) -> None:
    with model_path.open("rb") as file:
        pipeline = pickle.load(file)

    records = load_json_lines(data_path)
    texts = [record["text"] for record in records]
    ids = [int(record["id"]) for record in records]
    preds = pipeline.predict(texts).tolist()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        file.write("id,pred_label\n")
        for sample_id, pred in zip(ids, preds):
            file.write(f"{sample_id},{pred}\n")

    print(f"预测结果已保存到: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 RF 模型进行测试集预测")
    parser.add_argument("--model-path", type=Path, default=BASE_DIR / "outputs" / "rf" / "rf_model.pkl", help="模型文件路径")
    parser.add_argument("--data-path", type=Path, default=BASE_DIR / "outputs" / "data" / "test_processed.json", help="测试数据路径")
    parser.add_argument("--output-path", type=Path, default=BASE_DIR / "outputs" / "rf" / "test_pred_rf.csv", help="预测结果路径")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predict(args.model_path, args.data_path, args.output_path)


if __name__ == "__main__":
    main()
