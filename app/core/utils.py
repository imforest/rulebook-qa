from __future__ import annotations

import hashlib
from pathlib import Path


def stable_chunk_id(rulebook_id: str, text: str, index: int) -> str:
    seed = f"{rulebook_id}:{index}:{text}".encode("utf-8")
    digest = hashlib.sha256(seed).hexdigest()[:16]
    return f"{rulebook_id}-{digest}"


def normalize_rulebook_id(path: Path) -> str:
    return path.stem.lower().replace(" ", "-")
