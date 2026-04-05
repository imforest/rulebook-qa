from __future__ import annotations

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.core.schemas import EmbeddingName
from app.core.settings import get_settings


@lru_cache(maxsize=2)
def _load_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def embed_texts(embedding: EmbeddingName, texts: list[str]) -> list[list[float]]:
    settings = get_settings()
    model_name = settings.qwen_embedding_model if embedding == "qwen" else settings.bge_embedding_model
    model = _load_model(model_name)
    vectors = model.encode(texts, normalize_embeddings=True)
    return vectors.tolist()


def embed_query(embedding: EmbeddingName, text: str) -> list[float]:
    return embed_texts(embedding, [text])[0]
