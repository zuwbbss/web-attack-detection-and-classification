from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"


def load_json_lines(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


class AttackDataset(Dataset):
    def __init__(self, records: list[dict], tokenizer: AutoTokenizer, max_length: int, with_labels: bool = True) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.with_labels = with_labels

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
        item = {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
        }
        if self.with_labels:
            item["labels"] = torch.tensor(int(record["label"]), dtype=torch.long)
        return item


@dataclass
class TrainConfig:
    model_name: str
    max_length: int
    batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    seed: int
    log_interval: int
    local_files_only: bool


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_metrics(true_labels: list[int], pred_labels: list[int]) -> dict:
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        true_labels,
        pred_labels,
        average="macro",
        zero_division=0,
    )
    _, _, weighted_f1, _ = precision_recall_fscore_support(
        true_labels,
        pred_labels,
        average="weighted",
        zero_division=0,
    )
    return {
        "model_name": "bert_classifier",
        "accuracy": round(accuracy_score(true_labels, pred_labels), 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
    }


def resolve_model_name(model_name: str) -> str:
    local_model_dir = MODEL_DIR / model_name
    if local_model_dir.is_dir():
        return str(local_model_dir)
    return model_name


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def save_predictions(path: Path, ids: list[int], labels: list[int], preds: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        file.write("id,true_label,pred_label\n")
        for sample_id, label, pred in zip(ids, labels, preds):
            file.write(f"{sample_id},{label},{pred}\n")


def run_epoch(model, loader, optimizer, scheduler, device, log_interval: int) -> float:
    model.train()
    total_loss = 0.0
    for step, batch in enumerate(loader, start=1):
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        if log_interval > 0 and (step % log_interval == 0 or step == len(loader)):
            print(f"\r  step {step}/{len(loader)}  loss={total_loss / step:.4f}", end="", flush=True)
    print(flush=True)
    return total_loss / max(1, len(loader))


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[float, list[int]]:
    model.eval()
    losses: list[float] = []
    predictions: list[int] = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**batch)
        losses.append(outputs.loss.item())
        predictions.extend(torch.argmax(outputs.logits, dim=1).cpu().tolist())
    return (sum(losses) / max(1, len(losses))), predictions


def train(data_dir: Path, output_dir: Path, config: TrainConfig) -> None:
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_records = load_json_lines(data_dir / "train_processed.json")
    valid_records = load_json_lines(data_dir / "valid_processed.json")
    label_config = json.loads((data_dir / "label_config.json").read_text(encoding="utf-8"))
    num_labels = len(label_config)

    model_source = resolve_model_name(config.model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=config.local_files_only)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source,
        num_labels=num_labels,
        local_files_only=config.local_files_only,
    )
    model.to(device)

    train_dataset = AttackDataset(train_records, tokenizer, config.max_length, with_labels=True)
    valid_dataset = AttackDataset(valid_records, tokenizer, config.max_length, with_labels=True)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=config.batch_size, shuffle=False)

    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    total_steps = len(train_loader) * config.epochs
    warmup_steps = math.ceil(total_steps * config.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    best_macro_f1 = -1.0
    best_metrics: dict | None = None
    valid_ids = [int(record["id"]) for record in valid_records]
    valid_labels = [int(record["label"]) for record in valid_records]

    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config.epochs + 1):
        print(f"\n[Epoch {epoch}/{config.epochs}]  device={device}", flush=True)
        train_loss = run_epoch(model, train_loader, optimizer, scheduler, device, config.log_interval)
        valid_loss, valid_preds = evaluate(model, valid_loader, device)
        metrics = build_metrics(valid_labels, valid_preds)
        metrics["train_loss"] = round(train_loss, 6)
        metrics["valid_loss"] = round(valid_loss, 6)
        metrics["epoch"] = epoch

        print(json.dumps(metrics, ensure_ascii=False, indent=2))

        if metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = metrics["macro_f1"]
            best_metrics = metrics
            model.save_pretrained(output_dir / "best_model")
            tokenizer.save_pretrained(output_dir / "best_model")
            save_predictions(output_dir / "valid_pred_bert.csv", valid_ids, valid_labels, valid_preds)
            save_json(output_dir / "bert_metrics.json", metrics)

    if best_metrics is None:
        raise RuntimeError("BERT 训练未生成有效结果")

    print(f"最佳模型已保存到: {output_dir / 'best_model'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 BERT 文本分类模型")
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "outputs" / "data", help="预处理数据目录")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "outputs" / "bert", help="BERT 输出目录")
    parser.add_argument("--model-name", type=str, default="bert-base-chinese", help="预训练模型名称，若 models 下存在同名目录则优先使用本地目录")
    parser.add_argument("--max-length", type=int, default=256, help="最大序列长度")
    parser.add_argument("--batch-size", type=int, default=16, help="批大小")
    parser.add_argument("--epochs", type=int, default=3, help="训练轮数")
    parser.add_argument("--learning-rate", type=float, default=2e-5, help="学习率")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="权重衰减")
    parser.add_argument("--warmup-ratio", type=float, default=0.1, help="预热比例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--log-interval", type=int, default=1, help="训练日志打印间隔，单位为 step")
    parser.add_argument("--local-files-only", action="store_true", default=True, help="仅使用本地模型文件，不访问远程仓库")
    parser.add_argument("--allow-remote-model", action="store_false", dest="local_files_only", help="允许在本地模型不存在时访问远程仓库")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainConfig(
        model_name=args.model_name,
        max_length=args.max_length,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        seed=args.seed,
        log_interval=args.log_interval,
        local_files_only=args.local_files_only,
    )
    train(args.data_dir, args.output_dir, config)


if __name__ == "__main__":
    main()
