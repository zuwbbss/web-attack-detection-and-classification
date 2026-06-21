from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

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


def build_pipeline(max_features: int, n_estimators: int, random_state: int) -> Pipeline:
    # 基线模型保持简单，便于课程项目快速训练与解释。
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    max_features=max_features,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=None,
                    min_samples_split=2,
                    min_samples_leaf=1,
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )


def compute_metrics(true_labels: list[int], pred_labels: list[int]) -> dict:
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
        "model_name": "tfidf_random_forest",
        "accuracy": round(accuracy_score(true_labels, pred_labels), 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
    }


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


def train_model(data_dir: Path, output_dir: Path, max_features: int, n_estimators: int, random_state: int) -> None:
    train_records = load_json_lines(data_dir / "train_processed.json")
    valid_records = load_json_lines(data_dir / "valid_processed.json")

    train_texts = [record["text"] for record in train_records]
    train_labels = [int(record["label"]) for record in train_records]
    valid_texts = [record["text"] for record in valid_records]
    valid_labels = [int(record["label"]) for record in valid_records]
    valid_ids = [int(record["id"]) for record in valid_records]

    pipeline = build_pipeline(max_features=max_features, n_estimators=n_estimators, random_state=random_state)
    pipeline.fit(train_texts, train_labels)

    valid_preds = pipeline.predict(valid_texts).tolist()
    metrics = compute_metrics(valid_labels, valid_preds)

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "rf_model.pkl").open("wb") as file:
        pickle.dump(pipeline, file)

    save_json(output_dir / "rf_metrics.json", metrics)
    save_predictions(output_dir / "valid_pred_rf.csv", valid_ids, valid_labels, valid_preds)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"模型已保存到: {output_dir / 'rf_model.pkl'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 TF-IDF + RandomForest 基线模型")
    parser.add_argument("--data-dir", type=Path, default=BASE_DIR / "outputs" / "data", help="预处理数据目录")
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR / "outputs" / "rf", help="RF 输出目录")
    parser.add_argument("--max-features", type=int, default=20000, help="TF-IDF 最大特征数")
    parser.add_argument("--n-estimators", type=int, default=300, help="随机森林树数量")
    parser.add_argument("--random-state", type=int, default=42, help="随机种子")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_model(args.data_dir, args.output_dir, args.max_features, args.n_estimators, args.random_state)


if __name__ == "__main__":
    main()
