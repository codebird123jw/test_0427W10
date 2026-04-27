from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Callable

from .types import Document, RetrievalResult


def default_tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    """Simple BM25 retriever.

    Reference:
    - Robertson, S. and Zaragoza, H. (2009). The Probabilistic Relevance
      Framework: BM25 and Beyond.
    """

    def __init__(
        self,
        tokenizer: Callable[[str], list[str]] = default_tokenize,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.tokenizer = tokenizer
        self.k1 = k1
        self.b = b
        self.documents: list[Document] = []
        self._doc_tokens: list[list[str]] = []
        self._doc_lens: list[int] = []
        self._avgdl = 0.0
        self._term_freqs: list[Counter[str]] = []
        self._doc_freqs: dict[str, int] = {}
        self._idf: dict[str, float] = {}

    def fit(self, documents: list[Document]) -> None:
        self.documents = documents
        self._doc_tokens = [self.tokenizer(doc.text) for doc in documents]
        self._doc_lens = [len(tokens) for tokens in self._doc_tokens]
        self._avgdl = sum(self._doc_lens) / max(len(self._doc_lens), 1)
        self._term_freqs = [Counter(tokens) for tokens in self._doc_tokens]

        doc_freqs = defaultdict(int)
        for tokens in self._doc_tokens:
            for token in set(tokens):
                doc_freqs[token] += 1

        self._doc_freqs = dict(doc_freqs)
        n_docs = len(self.documents)
        self._idf = {
            token: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for token, freq in self._doc_freqs.items()
        }

    def search(self, query: str, top_k: int = 10) -> list[RetrievalResult]:
        if not self.documents:
            return []

        q_tokens = self.tokenizer(query)
        scores = [0.0 for _ in self.documents]

        for idx, tf in enumerate(self._term_freqs):
            doc_len = self._doc_lens[idx]
            for token in q_tokens:
                freq = tf.get(token, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(token, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * doc_len / max(self._avgdl, 1e-8))
                scores[idx] += idf * (freq * (self.k1 + 1.0)) / max(denom, 1e-8)

        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        results: list[RetrievalResult] = []
        for rank, (doc_idx, score) in enumerate(ranked, start=1):
            doc = self.documents[doc_idx]
            results.append(
                RetrievalResult(
                    doc_id=doc.doc_id,
                    text=doc.text,
                    score=float(score),
                    rank=rank,
                    source="bm25",
                    metadata=doc.metadata.copy(),
                )
            )
        return results

