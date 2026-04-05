from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ChunkSpec:
    chunk_size: int = 900
    chunk_overlap: int = 150


@dataclass
class TextSpan:
    section: str | None
    text: str


def split_sections(markdown_text: str) -> list[TextSpan]:
    lines = markdown_text.splitlines()
    spans: list[TextSpan] = []

    current_section: str | None = None
    buff: list[str] = []

    def flush() -> None:
        if not buff:
            return
        joined = "\n".join(buff).strip()
        if joined:
            spans.append(TextSpan(section=current_section, text=joined))
        buff.clear()

    for line in lines:
        if line.startswith("#"):
            flush()
            current_section = line.lstrip("#").strip() or None
            continue
        buff.append(line)

    flush()
    return spans


def chunk_text(text: str, spec: ChunkSpec) -> list[str]:
    if len(text) <= spec.chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + spec.chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = max(end - spec.chunk_overlap, 0)
    return chunks
