from __future__ import annotations

import re
from pathlib import Path

_SAFE_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def slugify(text: str, *, max_length: int = 64) -> str:
    """Filesystem-safe slug. Collapses runs of unsafe chars to '-'."""
    text = text.strip().lower()
    text = _SAFE_RE.sub("-", text).strip("-")
    return (text or "untitled")[:max_length]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
