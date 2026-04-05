from __future__ import annotations

from pathlib import Path


def discover_markdown_files(base_dir: Path) -> list[Path]:
    if not base_dir.exists():
        return []
    return sorted(p for p in base_dir.glob("*.md") if p.is_file())


def load_markdown(path: Path) -> str:
    return path.read_text(encoding="utf-8")
