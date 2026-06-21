from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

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


class PredictDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer: AutoTokenizer, max_length: int) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        record = self.records[index]
        encoded = self.tokenizer(
            record["text"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
        }


@torch.no_grad()
def predict(model_dir: Path, data_path: Path, output_path: Path, max_length: int, batch_size: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    records = load_json_lines(data_path)
    dataset = PredictDataset(records, tokenizer, max_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    predictions: list[int] = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        logits = model(**batch).logits
        predictions.extend(torch.argmax(logits, dim=1).cpu().tolist())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        file.write("id,pred_label\n")
        for record, pred in zip(records, predictions):
            file.write(f"{int(record['id'])},{pred}\n")

    print(f"预测结果已保存到: {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 BERT 模型进行测试集预测")
    parser.add_argument("--model-dir", type=Path, default=BASE_DIR / "outputs" / "bert" / "best_model", help="模型目录")
    parser.add_argument("--data-path", type=Path, default=BASE_DIR / "outputs" / "data" / "test_processed.json", help="测试数据路径")
    parser.add_argument("--output-path", type=Path, default=BASE_DIR / "outputs" / "bert" / "test_pred_bert.csv", help="预测结果路径")
    parser.add_argument("--max-length", type=int, default=256, help="最大序列长度")
    parser.add_argument("--batch-size", type=int, default=16, help="批大小")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predict(args.model_dir, args.data_path, args.output_path, args.max_length, args.batch_size)


if __name__ == "__main__":
    main()
