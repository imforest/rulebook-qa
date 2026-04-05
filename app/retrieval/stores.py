from __future__ import annotations

from typing import Any

from opensearchpy import OpenSearch
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.core.schemas import RuleChunk, SearchHit, StoreName
from app.core.settings import get_settings


def _collection_name(embedding: str) -> str:
    return f"rulebook_{embedding}"


class QdrantStore:
    def __init__(self) -> None:
        settings = get_settings()
        self.client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)

    def ensure(self, embedding: str, vector_size: int) -> str:
        name = _collection_name(embedding)
        collections = self.client.get_collections().collections
        existing = {c.name for c in collections}
        if name not in existing:
            self.client.create_collection(
                collection_name=name,
                vectors_config=qmodels.VectorParams(size=vector_size, distance=qmodels.Distance.COSINE),
            )
        return name

    def upsert(self, embedding: str, chunks: list[RuleChunk], vectors: list[list[float]]) -> int:
        if not chunks:
            return 0
        collection = self.ensure(embedding, len(vectors[0]))
        points = []
        for chunk, vec in zip(chunks, vectors):
            payload = chunk.model_dump()
            points.append(qmodels.PointStruct(id=chunk.chunk_id, vector=vec, payload=payload))

        self.client.upsert(collection_name=collection, points=points)
        return len(points)

    def search(self, embedding: str, vector: list[float], top_k: int) -> list[SearchHit]:
        collection = self.ensure(embedding, len(vector))
        points = self.client.search(collection_name=collection, query_vector=vector, limit=top_k)

        hits: list[SearchHit] = []
        for pt in points:
            payload = dict(pt.payload or {})
            chunk = RuleChunk.model_validate(payload)
            hits.append(SearchHit(chunk=chunk, score=float(pt.score or 0.0)))
        return hits


class OpenSearchStore:
    def __init__(self) -> None:
        settings = get_settings()
        self.client = OpenSearch(
            hosts=[{"host": settings.opensearch_host, "port": settings.opensearch_port}],
            http_auth=(settings.opensearch_user, settings.opensearch_password),
            use_ssl=False,
            verify_certs=False,
            ssl_show_warn=False,
        )

    def ensure(self, embedding: str, vector_size: int) -> str:
        index_name = _collection_name(embedding)
        if self.client.indices.exists(index=index_name):
            return index_name

        body = {
            "settings": {
                "analysis": {
                    "analyzer": {
                        "ko_nori": {
                            "type": "custom",
                            "tokenizer": "nori_tokenizer",
                            "filter": ["nori_readingform", "lowercase"],
                        }
                    }
                }
            },
            "mappings": {
                "properties": {
                    "chunk_id": {"type": "keyword"},
                    "rulebook_id": {"type": "keyword"},
                    "rulebook_title": {"type": "text", "analyzer": "ko_nori"},
                    "text": {"type": "text", "analyzer": "ko_nori"},
                    "source_path": {"type": "keyword"},
                    "source_link": {"type": "keyword"},
                    "section": {"type": "text", "analyzer": "ko_nori"},
                    "page": {"type": "integer"},
                    "vector": {"type": "dense_vector", "dims": vector_size},
                }
            },
        }
        self.client.indices.create(index=index_name, body=body)
        return index_name

    def upsert(self, embedding: str, chunks: list[RuleChunk], vectors: list[list[float]]) -> int:
        if not chunks:
            return 0
        index = self.ensure(embedding, len(vectors[0]))

        for chunk, vector in zip(chunks, vectors):
            doc = chunk.model_dump()
            doc["vector"] = vector
            self.client.index(index=index, id=chunk.chunk_id, body=doc, refresh=False)

        self.client.indices.refresh(index=index)
        return len(chunks)

    def search(self, embedding: str, vector: list[float], top_k: int) -> list[SearchHit]:
        index = self.ensure(embedding, len(vector))
        query: dict[str, Any] = {
            "size": top_k,
            "query": {
                "script_score": {
                    "query": {"match_all": {}},
                    "script": {
                        "source": "cosineSimilarity(params.q, doc['vector']) + 1.0",
                        "params": {"q": vector},
                    },
                }
            },
        }

        resp = self.client.search(index=index, body=query)
        out: list[SearchHit] = []
        for item in resp.get("hits", {}).get("hits", []):
            src = dict(item.get("_source", {}))
            src.pop("vector", None)
            score = float(item.get("_score", 0.0)) - 1.0
            out.append(SearchHit(chunk=RuleChunk.model_validate(src), score=score))
        return out


class VectorStore:
    def __init__(self, store: StoreName) -> None:
        self.store_name = store
        if store == "qdrant":
            self.impl: QdrantStore | OpenSearchStore = QdrantStore()
        else:
            self.impl = OpenSearchStore()

    def upsert(self, embedding: str, chunks: list[RuleChunk], vectors: list[list[float]]) -> int:
        return self.impl.upsert(embedding, chunks, vectors)

    def search(self, embedding: str, vector: list[float], top_k: int) -> list[SearchHit]:
        return self.impl.search(embedding, vector, top_k)
