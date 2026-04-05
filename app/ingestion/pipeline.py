from __future__ import annotations

from pathlib import Path

from app.core.schemas import RuleChunk
from app.core.utils import normalize_rulebook_id, stable_chunk_id
from app.ingestion.chunker import ChunkSpec, chunk_text, split_sections
from app.ingestion.loader import load_markdown


def build_chunks_from_markdown(path: Path, chunk_size: int, chunk_overlap: int) -> list[RuleChunk]:
    markdown = load_markdown(path)
    rulebook_id = normalize_rulebook_id(path)
    spec = ChunkSpec(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    chunks: list[RuleChunk] = []
    global_index = 0

    for span in split_sections(markdown):
        text_chunks = chunk_text(span.text, spec)
        for text in text_chunks:
            chunk_id = stable_chunk_id(rulebook_id, text, global_index)
            chunks.append(
                RuleChunk(
                    chunk_id=chunk_id,
                    rulebook_id=rulebook_id,
                    rulebook_title=path.stem,
                    text=text,
                    source_path=str(path),
                    source_link=f"{path.name}#{chunk_id}",
                    section=span.section,
                    page=None,
                )
            )
            global_index += 1

    return chunks
