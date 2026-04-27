from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from .bm25 import BM25Retriever
from .dense import DenseRetriever, LocalHashEncoder, SentenceTransformerEncoder
from .types import Document, RetrievalResult, RetrievalTrace


def _make_default_logger() -> logging.Logger:
    logger = logging.getLogger("hybrid_rag")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(handler)
    logger.propagate = False
    return logger


class HybridRetriever:
    """Hybrid retrieval with BM25 + Dense + optional RRF dedup fusion.

    References in implementation:
    - Cormack et al. (SIGIR 2009): Reciprocal Rank Fusion (RRF).
    - Karpukhin et al. (EMNLP 2020): Dense retrieval evaluation protocol.
    """

    def __init__(
        self,
        documents: Iterable[Document],
        *,
        dense_model_name: str = "BAAI/bge-m3",
        dense_device: str | None = None,
        prefer_bge: bool = True,
        keep_duplicates: bool = False,
        rrf_k: int = 60,
        logger: logging.Logger | None = None,
    ) -> None:
        self.keep_duplicates = keep_duplicates
        self.rrf_k = rrf_k
        self.logger = logger or _make_default_logger()
        self.documents = list(documents)

        if not self.documents:
            raise ValueError("HybridRetriever requires at least one document.")

        self.bm25 = BM25Retriever()
        self.bm25.fit(self.documents)

        encoder = self._build_encoder(
            dense_model_name,
            prefer_bge=prefer_bge,
            dense_device=dense_device,
        )
        self.dense = DenseRetriever(encoder=encoder)
        self.dense.fit(self.documents)

    def _build_encoder(
        self,
        dense_model_name: str,
        *,
        prefer_bge: bool,
        dense_device: str | None,
    ):
        if not prefer_bge:
            self.logger.info("Dense backend: LocalHashEncoder (offline mode).")
            return LocalHashEncoder()

        resolved_model_name = dense_model_name
        # Prefer local cache if present to avoid network dependency.
        if dense_model_name == "BAAI/bge-m3":
            local_model_dir = Path.cwd() / "model_cache" / "BAAI_bge-m3"
            if local_model_dir.exists():
                resolved_model_name = str(local_model_dir)
                self.logger.info("Dense backend local cache: %s", resolved_model_name)

        try:
            self.logger.info("Dense backend: %s", resolved_model_name)
            if dense_device:
                self.logger.info("Dense device: %s", dense_device)
            return SentenceTransformerEncoder(
                model_name=resolved_model_name,
                device=dense_device,
            )
        except Exception as exc:
            if dense_device and dense_device.startswith("cuda"):
                self.logger.warning(
                    "Cannot load %s on %s, retry on cpu. reason=%s",
                    resolved_model_name,
                    dense_device,
                    exc,
                )
                try:
                    return SentenceTransformerEncoder(
                        model_name=resolved_model_name,
                        device="cpu",
                    )
                except Exception as cpu_exc:
                    self.logger.warning(
                        "CPU retry failed for %s, fallback to LocalHashEncoder. reason=%s",
                        resolved_model_name,
                        cpu_exc,
                    )
            self.logger.warning(
                "Cannot load %s, fallback to LocalHashEncoder. reason=%s",
                resolved_model_name,
                exc,
            )
            return LocalHashEncoder()

    def retrieve(
        self,
        query: str,
        *,
        top_k_sparse: int = 10,
        top_k_dense: int = 10,
        top_k_final: int = 20,
        keep_duplicates: bool | None = None,
    ) -> RetrievalTrace:
        effective_keep_duplicates = (
            self.keep_duplicates if keep_duplicates is None else keep_duplicates
        )

        bm25_results = self.bm25.search(query, top_k=top_k_sparse)
        dense_results = self.dense.search(query, top_k=top_k_dense)

        self._log_stage("(A) BM25", bm25_results)
        self._log_stage("(B) Dense", dense_results)

        if effective_keep_duplicates:
            final_results = self._merge_with_duplicates(
                bm25_results=bm25_results,
                dense_results=dense_results,
                top_k_final=top_k_final,
            )
        else:
            final_results = self._fuse_rrf(
                bm25_results=bm25_results,
                dense_results=dense_results,
                top_k_final=top_k_final,
            )

        self._log_stage("(C) Final", final_results)
        return RetrievalTrace(
            query=query,
            bm25_results=bm25_results,
            dense_results=dense_results,
            final_results=final_results,
        )

    def _merge_with_duplicates(
        self,
        *,
        bm25_results: list[RetrievalResult],
        dense_results: list[RetrievalResult],
        top_k_final: int,
    ) -> list[RetrievalResult]:
        merged = bm25_results + dense_results
        merged = merged[:top_k_final]
        output: list[RetrievalResult] = []
        for rank, item in enumerate(merged, start=1):
            output.append(
                RetrievalResult(
                    doc_id=item.doc_id,
                    text=item.text,
                    score=item.score,
                    rank=rank,
                    source=item.source,
                    metadata=item.metadata.copy(),
                    contributions=[f"{item.source}#{item.rank}"],
                )
            )
        return output

    def _fuse_rrf(
        self,
        *,
        bm25_results: list[RetrievalResult],
        dense_results: list[RetrievalResult],
        top_k_final: int,
    ) -> list[RetrievalResult]:
        # Reciprocal Rank Fusion (RRF), Cormack et al., SIGIR 2009.
        rrf_scores: dict[str, float] = defaultdict(float)
        exemplar: dict[str, RetrievalResult] = {}
        contribution_map: dict[str, list[str]] = defaultdict(list)

        for source_name, result_list in (
            ("bm25", bm25_results),
            ("dense", dense_results),
        ):
            for rank, item in enumerate(result_list, start=1):
                rrf_scores[item.doc_id] += 1.0 / (self.rrf_k + rank)
                contribution_map[item.doc_id].append(f"{source_name}#{rank}")
                exemplar.setdefault(item.doc_id, item)

        ranked_ids = sorted(rrf_scores.keys(), key=lambda d: rrf_scores[d], reverse=True)
        ranked_ids = ranked_ids[:top_k_final]

        output: list[RetrievalResult] = []
        for final_rank, doc_id in enumerate(ranked_ids, start=1):
            base = exemplar[doc_id]
            output.append(
                RetrievalResult(
                    doc_id=doc_id,
                    text=base.text,
                    score=rrf_scores[doc_id],
                    rank=final_rank,
                    source="hybrid_rrf",
                    metadata=base.metadata.copy(),
                    contributions=contribution_map[doc_id],
                )
            )
        return output

    def _log_stage(self, stage: str, results: list[RetrievalResult]) -> None:
        self.logger.info("%s output size=%d", stage, len(results))
        for item in results:
            preview = " ".join(item.text.split())[:100]
            self.logger.info(
                "%s rank=%02d id=%s score=%.6f contrib=%s text=%s",
                stage,
                item.rank,
                item.doc_id,
                item.score,
                ",".join(item.contributions) if item.contributions else "-",
                preview,
            )
