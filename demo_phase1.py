from __future__ import annotations

from hybrid_rag import Document, HybridRetriever


def build_demo_docs() -> list[Document]:
    return [
        Document(
            doc_id="d1",
            text="Reciprocal Rank Fusion combines multiple ranked lists by summing reciprocal rank scores.",
            metadata={"topic": "rrf"},
        ),
        Document(
            doc_id="d2",
            text="BM25 is a sparse retrieval method from the probabilistic relevance framework.",
            metadata={"topic": "bm25"},
        ),
        Document(
            doc_id="d3",
            text="BGE-M3 provides multilingual and multi-granularity embeddings for dense retrieval tasks.",
            metadata={"topic": "bge"},
        ),
        Document(
            doc_id="d4",
            text="Dense retrieval improves semantic matching by embedding queries and passages in the same space.",
            metadata={"topic": "dense"},
        ),
        Document(
            doc_id="d5",
            text="Hybrid retrieval often fuses sparse and dense candidates to improve recall for open-domain QA.",
            metadata={"topic": "hybrid"},
        ),
        Document(
            doc_id="d6",
            text="MRR evaluates the rank of the first relevant result and rewards earlier matches.",
            metadata={"topic": "metric"},
        ),
    ]


def main() -> None:
    retriever = HybridRetriever(
        documents=build_demo_docs(),
        dense_model_name="BAAI/bge-m3",
        prefer_bge=True,
        keep_duplicates=False,
    )
    trace = retriever.retrieve(
        query="How does reciprocal rank fusion merge BM25 and dense retrieval results?",
        top_k_sparse=10,
        top_k_dense=10,
        top_k_final=20,
    )

    print("\n=== FINAL TOP RESULTS ===")
    for item in trace.final_results:
        print(
            f"rank={item.rank:02d} doc_id={item.doc_id} "
            f"score={item.score:.6f} src={item.source} contrib={item.contributions}"
        )


if __name__ == "__main__":
    main()

