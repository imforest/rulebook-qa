from __future__ import annotations

from pathlib import Path

from app.core.schemas import EmbeddingName, IngestRequest, IngestResponse, SearchHit, StoreName
from app.core.settings import get_settings
from app.ingestion.loader import discover_markdown_files
from app.ingestion.pipeline import build_chunks_from_markdown
from app.retrieval.embeddings import embed_query, embed_texts
from app.retrieval.stores import VectorStore


def ingest_rulebooks(req: IngestRequest) -> IngestResponse:
    settings = get_settings()

    if req.rulebook_paths:
        files = [Path(p) for p in req.rulebook_paths]
    else:
        files = discover_markdown_files(settings.rulebook_dir)

    all_chunks = []
    for path in files:
        if path.exists() and path.suffix.lower() == ".md":
            all_chunks.extend(build_chunks_from_markdown(path, req.chunk_size, req.chunk_overlap))

    vectors = embed_texts(req.embedding, [c.text for c in all_chunks]) if all_chunks else []
    store = VectorStore(req.store)
    indexed = store.upsert(req.embedding, all_chunks, vectors)

    return IngestResponse(
        embedding=req.embedding,
        store=req.store,
        indexed_chunks=indexed,
        rulebooks=[f.name for f in files],
    )


def search_chunks(
    question: str,
    embedding: EmbeddingName,
    store_name: StoreName,
    top_k: int,
) -> list[SearchHit]:
    query_vec = embed_query(embedding, question)
    store = VectorStore(store_name)
    return store.search(embedding, query_vec, top_k)
