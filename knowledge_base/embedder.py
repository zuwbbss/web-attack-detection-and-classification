"""嵌入模型封装"""
from sentence_transformers import SentenceTransformer
from functools import lru_cache


@lru_cache(maxsize=1)
def get_embedder(model_name: str = "BAAI/bge-small-zh-v1.5"):
    return SentenceTransformer(model_name)


def embed_text(text: str) -> list[float]:
    return get_embedder().encode(text).tolist()


def embed_batch(texts: list[str]) -> list[list[float]]:
    return get_embedder().encode(texts).tolist()
