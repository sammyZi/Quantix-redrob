"""
Streaming candidate loader.

Reads candidates.jsonl or candidates.jsonl.gz line by line so memory stays
bounded regardless of pool size. Yields parsed dicts.
"""

import gzip
import json
import io
from typing import Iterator, Dict, Any

try:
    import orjson  # optional: ~2-3x faster JSON parsing
    _loads = orjson.loads
except ImportError:  # pragma: no cover - fallback keeps repro working anywhere
    _loads = json.loads


def open_candidates(path: str) -> io.TextIOBase:
    """Open a .jsonl or .jsonl.gz file as UTF-8 text."""
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def iter_candidates(path: str) -> Iterator[Dict[str, Any]]:
    """Yield one candidate dict per non-empty line."""
    with open_candidates(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield _loads(line)
            except (json.JSONDecodeError, ValueError):
                # Skip malformed lines rather than crash the whole run.
                continue
