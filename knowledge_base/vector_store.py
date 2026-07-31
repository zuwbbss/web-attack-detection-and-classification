"""Milvus 向量库封装"""
import json
from pathlib import Path
from typing import Optional
from pymilvus import connections, Collection, CollectionSchema, FieldSchema, DataType, utility
from agent_core.config import get_settings
from agent_core.logger import get_logger
from knowledge_base.embedder import embed_text

logger = get_logger(__name__)

COLLECTION_NAME = "threat_intel"
DIMENSION = 512  # bge-small-zh 的维度


def _connect():
    settings = get_settings()
    connections.connect(host=settings.milvus_host, port=settings.milvus_port)


def init_collection():
    """初始化威胁情报集合"""
    _connect()
    if utility.has_collection(COLLECTION_NAME):
        collection = Collection(COLLECTION_NAME)
        collection.load()
        return collection

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="source_id", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="type", dtype=DataType.VARCHAR, max_length=64),
        FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=8192),
        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=DIMENSION),
    ]
    schema = CollectionSchema(fields, description="威胁情报知识库")
    collection = Collection(COLLECTION_NAME, schema)
    index_params = {"index_type": "IVF_FLAT", "metric_type": "IP", "params": {"nlist": 128}}
    collection.create_index("embedding", index_params)
    collection.load()
    return collection


def seed_from_json(path: str):
    """从 JSON 文件灌入种子知识"""
    collection = init_collection()
    path_obj = Path(path)
    if not path_obj.exists():
        logger.warning("vector_store.seed_file_not_found", path=path)
        return

    with path_obj.open("r", encoding="utf-8") as f:
        data = json.load(f)

    for item in data:
        content = f"{item['title']}。{item.get('description', '')}。缓解措施：{item.get('mitigation', '')}"
        embedding = embed_text(content)
        collection.insert([
            [item["id"]],
            [item["type"]],
            [item["title"]],
            [content],
            [embedding],
        ])
    collection.flush()
    logger.info("vector_store.seeded", path=path, count=len(data))


def search(query: str, top_k: int = 5, attack_type: Optional[str] = None) -> list[dict]:
    """检索威胁情报"""
    collection = init_collection()
    query_embedding = embed_text(query)
    search_params = {"metric_type": "IP", "params": {"nprobe": 10}}

    expr = f'type == "{attack_type}"' if attack_type else None
    results = collection.search(
        data=[query_embedding],
        anns_field="embedding",
        param=search_params,
        limit=top_k,
        expr=expr,
        output_fields=["source_id", "type", "title", "content"],
    )

    hits = []
    for hit in results[0]:
        hits.append({
            "id": hit.id,
            "score": hit.score,
            "source_id": hit.entity.get("source_id"),
            "type": hit.entity.get("type"),
            "title": hit.entity.get("title"),
            "content": hit.entity.get("content"),
        })
    return hits
