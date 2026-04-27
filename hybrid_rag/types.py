from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    doc_id: str
    text: str
    score: float
    rank: int
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)
    contributions: list[str] = field(default_factory=list)


@dataclass
class RetrievalTrace:
    query: str
    bm25_results: list[RetrievalResult]
    dense_results: list[RetrievalResult]
    final_results: list[RetrievalResult]

