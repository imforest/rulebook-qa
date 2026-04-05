from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


EmbeddingName = Literal["qwen", "bge"]
StoreName = Literal["qdrant", "opensearch"]
LlmName = Literal["gpt-oss", "llama"]


class RuleChunk(BaseModel):
    chunk_id: str
    rulebook_id: str
    rulebook_title: str
    text: str
    source_path: str
    source_link: str
    section: str | None = None
    page: int | None = None


class SearchHit(BaseModel):
    chunk: RuleChunk
    score: float


class IngestRequest(BaseModel):
    embedding: EmbeddingName
    store: StoreName
    rulebook_paths: list[str] = Field(default_factory=list)
    chunk_size: int = 900
    chunk_overlap: int = 150


class IngestResponse(BaseModel):
    embedding: EmbeddingName
    store: StoreName
    indexed_chunks: int
    rulebooks: list[str]


class AskRequest(BaseModel):
    question: str
    embedding: EmbeddingName
    store: StoreName
    llm: LlmName
    top_k: int | None = None


class SourceItem(BaseModel):
    chunk_id: str
    rulebook_title: str
    source_link: str
    score: float


class AskResponse(BaseModel):
    answer: str
    found: bool
    sources: list[SourceItem] = Field(default_factory=list)


class EvalItem(BaseModel):
    question: str
    expected_rulebook: str | None = None
    expected_keyword: str | None = None


class EvalRequest(BaseModel):
    embedding: EmbeddingName
    store: StoreName
    llm: LlmName
    items: list[EvalItem]
    top_k: int | None = None


class EvalResult(BaseModel):
    recall_at_k: float
    precision_at_k: float
    answered_rate: float
    grounded_rate: float
    created_at: datetime
    detail: list[dict]
