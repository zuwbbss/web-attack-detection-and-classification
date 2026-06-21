from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_LABEL_NAMES = {
    0: "normal",
    1: "sql_injection",
    2: "file_inclusion_or_path_traversal",
    3: "command_execution_or_rce",
    4: "header_or_protocol_attack",
    5: "xss",
}


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.lower() == "nan":
        return ""
    return re.sub(r"\s+", " ", text)


def compose_text(method: object, user_agent: object, url: object, refer: object, body: object) -> str:
    parts = {
        "METHOD": normalize_text(method),
        "URL": normalize_text(url),
        "UA": normalize_text(user_agent),
        "REFER": normalize_text(refer),
        "BODY": normalize_text(body),
    }
    return " ".join(f"{key}=[{value}]" for key, value in parts.items())


def read_text_lines(path: Path) -> list[str]:
    encodings = ("utf-8", "utf-8-sig", "gb18030")
    last_error: UnicodeDecodeError | None = None
    for encoding in encodings:
        try:
            with path.open("r", encoding=encoding) as file:
                return file.readlines()
        except UnicodeDecodeError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    return []


def normalize_id(value: object, fallback: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def load_json_lines(path: Path) -> list[dict]:
    records: list[dict] = []
    for line_number, raw_line in enumerate(read_text_lines(path), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} 第 {line_number} 行不是合法 JSON") from exc
        record = {
            "id": normalize_id(item.get("id"), len(records)),
            "text": normalize_text(item.get("text", "")),
        }
        label = item.get("label", item.get("lable"))
        if label is not None:
            record["label"] = int(label)
        records.append(record)
    return records


def load_train_csvs(train_dir: Path) -> list[dict]:
    records: list[dict] = []
    for csv_path in sorted(train_dir.glob("*.csv")):
        with csv_path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            for row in reader:
                records.append(
                    {
                        "id": int(row["id"]),
                        "text": compose_text(
                            row.get("method"),
                            row.get("user_agent"),
                            row.get("url"),
                            row.get("refer"),
                            row.get("body"),
                        ),
                        "label": int(row.get("label", row.get("lable", 0))),
                    }
                )
    return records


def load_test_csv(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            records.append(
                {
                    "id": int(row["id"]),
                    "text": compose_text(
                        row.get("method"),
                        row.get("user_agent"),
                        row.get("url"),
                        row.get("refer"),
                        row.get("body"),
                    ),
                }
            )
    return records


def stratified_split(records: list[dict], valid_ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    for record in records:
        grouped[int(record["label"])] .append(record)

    train_records: list[dict] = []
    valid_records: list[dict] = []
    rng = random.Random(seed)

    for label, label_records in grouped.items():
        rng.shuffle(label_records)
        valid_count = max(1, int(len(label_records) * valid_ratio)) if len(label_records) > 1 else 0
        valid_part = label_records[:valid_count]
        train_part = label_records[valid_count:]
        if not train_part and valid_part:
            train_part.append(valid_part.pop())
        train_records.extend(train_part)
        valid_records.extend(valid_part)

    train_records.sort(key=lambda item: int(item["id"]))
    valid_records.sort(key=lambda item: int(item["id"]))
    return train_records, valid_records


def build_label_config(records: Iterable[dict]) -> dict[str, str]:
    labels = sorted({int(record["label"]) for record in records if "label" in record})
    config: dict[str, str] = {}
    for label in labels:
        config[str(label)] = DEFAULT_LABEL_NAMES.get(label, f"class_{label}")
    return config


def build_dataset_stats(train_records: list[dict], valid_records: list[dict], test_records: list[dict]) -> dict:
    train_counter = Counter(int(record["label"]) for record in train_records)
    valid_counter = Counter(int(record["label"]) for record in valid_records)
    return {
        "train_size": len(train_records),
        "valid_size": len(valid_records),
        "test_size": len(test_records),
        "train_label_distribution": {str(key): value for key, value in sorted(train_counter.items())},
        "valid_label_distribution": {str(key): value for key, value in sorted(valid_counter.items())},
    }


def write_json_lines(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def prepare_datasets(data_dir: Path, output_dir: Path, valid_ratio: float, seed: int) -> None:
    train_json = data_dir / "train.json"
    valid_json = data_dir / "valid.json"
    test_json = data_dir / "test.json"

    if train_json.exists() and valid_json.exists() and test_json.exists():
        train_records = load_json_lines(train_json)
        valid_records = load_json_lines(valid_json)
        test_records = load_json_lines(test_json)
    else:
        train_records = load_train_csvs(data_dir / "train")
        test_records = load_test_csv(data_dir / "test" / "test.csv")
        train_records, valid_records = stratified_split(train_records, valid_ratio, seed)

    label_config = build_label_config(train_records + valid_records)
    dataset_stats = build_dataset_stats(train_records, valid_records, test_records)

    write_json_lines(output_dir / "train_processed.json", train_records)
    write_json_lines(output_dir / "valid_processed.json", valid_records)
    write_json_lines(output_dir / "test_processed.json", test_records)
    write_json(output_dir / "label_config.json", label_config)
    write_json(output_dir / "dataset_stats.json", dataset_stats)

    print(f"训练集样本数: {len(train_records)}")
    print(f"验证集样本数: {len(valid_records)}")
    print(f"测试集样本数: {len(test_records)}")
    print(f"输出目录: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="预处理 Web 攻击检测数据集")
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "data", help="原始数据目录")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "outputs" / "data", help="处理后数据输出目录")
    parser.add_argument("--valid-ratio", type=float, default=0.2, help="仅在缺少 valid.json 时使用的验证集划分比例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepare_datasets(args.data_dir, args.output_dir, args.valid_ratio, args.seed)


if __name__ == "__main__":
    main()
