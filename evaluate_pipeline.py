from __future__ import annotations

import argparse
import csv
import itertools
import json
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from hybrid_rag import Document, HybridRetriever


LOGGER = logging.getLogger("evaluate_pipeline")
if not LOGGER.handlers:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


# Evaluation setup references:
# - Karpukhin et al. (EMNLP 2020): DPR benchmark style metrics (HitRate, MRR).
# - "From BM25 to Corrective RAG" (arXiv, 2026/04): complex retrieval benchmarking motivation.

SINGLE_HOP_DATASETS = ["squad_v2", "trivia_qa", "boolq", "openbookqa", "sciq"]
MULTI_HOP_DATASETS = ["hotpotqa", "2wikimultihopqa", "musique", "wikihop", "qasc"]

DATASET_CANDIDATES: dict[str, list[dict[str, str]]] = {
    "squad_v2": [{"path": "squad_v2", "split": "validation"}],
    "trivia_qa": [
        {"path": "trivia_qa", "name": "rc", "split": "validation"},
        {"path": "trivia_qa", "split": "validation"},
    ],
    "boolq": [{"path": "boolq", "split": "validation"}],
    "openbookqa": [{"path": "openbookqa", "name": "main", "split": "validation"}],
    "sciq": [{"path": "sciq", "split": "validation"}],
    "hotpotqa": [{"path": "hotpot_qa", "name": "distractor", "split": "validation"}],
    "2wikimultihopqa": [{"path": "xanhho/2wikimultihopqa", "split": "validation"}],
    "musique": [
        {"path": "dgslibisey/MuSiQue", "split": "validation"},
        {"path": "dgslibisey/MuSiQue", "split": "dev"},
        {"path": "voidful/MuSiQue", "split": "validation"},
    ],
    "wikihop": [{"path": "qangaroo", "name": "wikihop", "split": "validation"}],
    "qasc": [{"path": "qasc", "split": "validation"}],
}


@dataclass
class EvalItem:
    query: str
    positive_doc_ids: set[str]
    answers: list[str]


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _extract_query(sample: dict[str, Any]) -> str:
    for key in ("question", "query", "question_stem", "prompt"):
        value = sample.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _extract_answers(sample: dict[str, Any]) -> list[str]:
    answers: list[str] = []
    answer_obj = sample.get("answers")
    if isinstance(answer_obj, dict):
        for key in ("text", "answer", "answers"):
            value = answer_obj.get(key)
            if isinstance(value, list):
                answers.extend([str(v) for v in value if str(v).strip()])
            elif isinstance(value, str) and value.strip():
                answers.append(value)
    elif isinstance(answer_obj, list):
        answers.extend([str(v) for v in answer_obj if str(v).strip()])
    elif isinstance(answer_obj, str) and answer_obj.strip():
        answers.append(answer_obj)

    for key in ("answer", "correct_answer", "best_answer"):
        value = sample.get(key)
        if isinstance(value, str) and value.strip():
            answers.append(value)

    deduped: list[str] = []
    seen = set()
    for answer in answers:
        norm = _normalize(answer)
        if norm and norm not in seen:
            deduped.append(answer)
            seen.add(norm)
    return deduped


def _flatten_text(obj: Any) -> list[str]:
    output: list[str] = []
    if isinstance(obj, str):
        text = obj.strip()
        if text:
            output.append(text)
    elif isinstance(obj, list):
        for item in obj:
            output.extend(_flatten_text(item))
    elif isinstance(obj, dict):
        for value in obj.values():
            output.extend(_flatten_text(value))
    return output


def _extract_contexts(sample: dict[str, Any]) -> list[str]:
    candidates: list[str] = []
    keys = [
        "context",
        "passage",
        "support",
        "fact1",
        "article",
        "paragraph",
        "paragraphs",
        "search_results",
        "entity_pages",
    ]
    for key in keys:
        if key in sample:
            candidates.extend(_flatten_text(sample[key]))

    unique: list[str] = []
    seen = set()
    for text in candidates:
        norm = _normalize(text)
        if len(norm) < 20:
            continue
        if norm not in seen:
            unique.append(text)
            seen.add(norm)
    return unique[:5]


def load_hf_subset(dataset_key: str, max_samples: int) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError:
        LOGGER.warning("datasets 套件未安裝，%s 會使用 synthetic 資料。", dataset_key)
        return []

    for candidate in DATASET_CANDIDATES.get(dataset_key, []):
        try:
            kwargs = candidate.copy()
            path = kwargs.pop("path")
            split = kwargs.pop("split", "validation")
            ds = load_dataset(path=path, split=split, streaming=True, **kwargs)
            subset = list(itertools.islice(ds, max_samples))
            LOGGER.info("Loaded %s from %s (%d samples)", dataset_key, path, len(subset))
            return subset
        except Exception as exc:
            LOGGER.warning("Skip candidate for %s: %s", dataset_key, exc)
    return []


def synthetic_samples(dataset_key: str, max_samples: int) -> list[dict[str, Any]]:
    base = [
        {
            "question": f"[{dataset_key}] What does reciprocal rank fusion do?",
            "context": "Reciprocal rank fusion combines multiple ranked lists and improves recall in hybrid retrieval.",
            "answer": "combines multiple ranked lists",
        },
        {
            "question": f"[{dataset_key}] What does BM25 represent in retrieval?",
            "context": "BM25 is a sparse lexical retrieval method in the probabilistic relevance framework.",
            "answer": "sparse lexical retrieval",
        },
        {
            "question": f"[{dataset_key}] Why use dense retrieval embeddings?",
            "context": "Dense retrieval captures semantic similarity and retrieves relevant passages beyond keyword overlap.",
            "answer": "semantic similarity",
        },
    ]
    return base[:max_samples]


def load_local_subset(cache_file: Path, max_samples: int) -> list[dict[str, Any]]:
    if not cache_file.exists():
        return []
    samples: list[dict[str, Any]] = []
    with cache_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(json.loads(line))
            if len(samples) >= max_samples:
                break
    if samples:
        LOGGER.info("Loaded local cache %s (%d samples)", cache_file, len(samples))
    return samples


def save_local_subset(cache_file: Path, samples: list[dict[str, Any]]) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with cache_file.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    LOGGER.info("Saved local cache %s (%d samples)", cache_file, len(samples))


def build_eval_data(
    dataset_key: str,
    max_samples: int,
    *,
    cache_dir: Path,
    prefer_local_cache: bool,
    refresh_cache: bool,
) -> tuple[list[Document], list[EvalItem]]:
    cache_file = cache_dir / f"{dataset_key}.jsonl"

    raw_samples: list[dict[str, Any]] = []
    if prefer_local_cache and not refresh_cache:
        raw_samples = load_local_subset(cache_file, max_samples=max_samples)

    if not raw_samples:
        raw_samples = load_hf_subset(dataset_key, max_samples=max_samples)
        if raw_samples:
            save_local_subset(cache_file, raw_samples)

    if not raw_samples:
        raw_samples = synthetic_samples(dataset_key, max_samples=max_samples)
        LOGGER.info("Use synthetic samples for %s (%d samples)", dataset_key, len(raw_samples))

    corpus: list[Document] = []
    items: list[EvalItem] = []

    for idx, sample in enumerate(raw_samples):
        query = _extract_query(sample)
        if not query:
            continue

        contexts = _extract_contexts(sample)
        if not contexts:
            contexts = [json.dumps(sample, ensure_ascii=False)]

        answers = _extract_answers(sample)

        positive_doc_ids: set[str] = set()
        answer_norms = [_normalize(a) for a in answers]

        for cidx, context in enumerate(contexts):
            doc_id = f"{dataset_key}_{idx}_{cidx}"
            corpus.append(
                Document(
                    doc_id=doc_id,
                    text=context,
                    metadata={"dataset": dataset_key, "sample_index": idx},
                )
            )
            norm_context = _normalize(context)
            if answer_norms and any(ans in norm_context for ans in answer_norms):
                positive_doc_ids.add(doc_id)

        if not positive_doc_ids and contexts:
            positive_doc_ids.add(f"{dataset_key}_{idx}_0")

        items.append(
            EvalItem(query=query, positive_doc_ids=positive_doc_ids, answers=answers)
        )

    return corpus, items


def _recall_at_k(ranked_doc_ids: list[str], positive_doc_ids: set[str], k: int) -> float:
    if not positive_doc_ids:
        return 0.0
    top_k = ranked_doc_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in positive_doc_ids)
    return hits / len(positive_doc_ids)


def _ndcg_at_k(ranked_doc_ids: list[str], positive_doc_ids: set[str], k: int) -> float:
    if not positive_doc_ids:
        return 0.0

    top_k = ranked_doc_ids[:k]
    dcg = 0.0
    for rank, doc_id in enumerate(top_k, start=1):
        if doc_id in positive_doc_ids:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(positive_doc_ids), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[index]


def evaluate_dataset(
    dataset_key: str,
    *,
    max_samples: int,
    dense_backend: str,
    dense_model_name: str,
    dense_device: str | None,
    verbose_retrieval: bool,
    cache_dir: Path,
    prefer_local_cache: bool,
    refresh_cache: bool,
) -> dict[str, float]:
    corpus, items = build_eval_data(
        dataset_key=dataset_key,
        max_samples=max_samples,
        cache_dir=cache_dir,
        prefer_local_cache=prefer_local_cache,
        refresh_cache=refresh_cache,
    )
    if not corpus or not items:
        return {
            "hit_rate@20": 0.0,
            "mrr": 0.0,
            "recall@5": 0.0,
            "recall@10": 0.0,
            "recall@20": 0.0,
            "ndcg@20": 0.0,
            "latency_ms_avg": 0.0,
            "latency_ms_p95": 0.0,
            "num_queries": 0,
        }

    retrieval_logger = logging.getLogger(f"hybrid_rag.{dataset_key}")
    retrieval_logger.setLevel(logging.INFO if verbose_retrieval else logging.WARNING)

    retriever = HybridRetriever(
        documents=corpus,
        dense_model_name=dense_model_name,
        dense_device=dense_device,
        prefer_bge=(dense_backend == "bge"),
        keep_duplicates=False,
        logger=retrieval_logger,
    )

    hits = 0
    rr_list: list[float] = []
    recall5_list: list[float] = []
    recall10_list: list[float] = []
    recall20_list: list[float] = []
    ndcg20_list: list[float] = []
    latency_ms_list: list[float] = []
    for item in items:
        start = time.perf_counter()
        trace = retriever.retrieve(item.query, top_k_sparse=10, top_k_dense=10, top_k_final=20)
        latency_ms_list.append((time.perf_counter() - start) * 1000.0)
        ranked_doc_ids = [r.doc_id for r in trace.final_results]

        matched_rank = 0
        for rank, doc_id in enumerate(ranked_doc_ids, start=1):
            if doc_id in item.positive_doc_ids:
                matched_rank = rank
                break

        if matched_rank > 0:
            hits += 1
            rr_list.append(1.0 / matched_rank)
        else:
            rr_list.append(0.0)
        recall5_list.append(_recall_at_k(ranked_doc_ids, item.positive_doc_ids, k=5))
        recall10_list.append(_recall_at_k(ranked_doc_ids, item.positive_doc_ids, k=10))
        recall20_list.append(_recall_at_k(ranked_doc_ids, item.positive_doc_ids, k=20))
        ndcg20_list.append(_ndcg_at_k(ranked_doc_ids, item.positive_doc_ids, k=20))

    return {
        "hit_rate@20": hits / max(len(items), 1),
        "mrr": mean(rr_list) if rr_list else 0.0,
        "recall@5": mean(recall5_list) if recall5_list else 0.0,
        "recall@10": mean(recall10_list) if recall10_list else 0.0,
        "recall@20": mean(recall20_list) if recall20_list else 0.0,
        "ndcg@20": mean(ndcg20_list) if ndcg20_list else 0.0,
        "latency_ms_avg": mean(latency_ms_list) if latency_ms_list else 0.0,
        "latency_ms_p95": _p95(latency_ms_list),
        "num_queries": float(len(items)),
    }


def aggregate_scores(scores: list[dict[str, float]]) -> dict[str, float]:
    valid = [s for s in scores if s["num_queries"] > 0]
    if not valid:
        return {
            "hit_rate@20": 0.0,
            "mrr": 0.0,
            "recall@5": 0.0,
            "recall@10": 0.0,
            "recall@20": 0.0,
            "ndcg@20": 0.0,
            "latency_ms_avg": 0.0,
            "latency_ms_p95": 0.0,
            "num_queries": 0,
        }

    total_q = sum(int(s["num_queries"]) for s in valid)
    weighted_keys = [
        "hit_rate@20",
        "mrr",
        "recall@5",
        "recall@10",
        "recall@20",
        "ndcg@20",
        "latency_ms_avg",
    ]
    aggregated = {
        key: sum(s[key] * s["num_queries"] for s in valid) / total_q
        for key in weighted_keys
    }
    aggregated["latency_ms_p95"] = max(s["latency_ms_p95"] for s in valid)
    aggregated["num_queries"] = total_q
    return aggregated


def write_dataset_csv(
    rows: list[dict[str, Any]],
    output_csv: Path,
) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "split",
        "dataset",
        "hit_rate@20",
        "mrr",
        "recall@5",
        "recall@10",
        "recall@20",
        "ndcg@20",
        "latency_ms_avg",
        "latency_ms_p95",
        "num_queries",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "split": row["split"],
                    "dataset": row["dataset"],
                    "hit_rate@20": f"{row['hit_rate@20']:.6f}",
                    "mrr": f"{row['mrr']:.6f}",
                    "recall@5": f"{row['recall@5']:.6f}",
                    "recall@10": f"{row['recall@10']:.6f}",
                    "recall@20": f"{row['recall@20']:.6f}",
                    "ndcg@20": f"{row['ndcg@20']:.6f}",
                    "latency_ms_avg": f"{row['latency_ms_avg']:.3f}",
                    "latency_ms_p95": f"{row['latency_ms_p95']:.3f}",
                    "num_queries": int(row["num_queries"]),
                }
            )
    LOGGER.info("Saved dataset metrics CSV -> %s", output_csv)


def write_summary_csv(
    single_total: dict[str, float],
    multi_total: dict[str, float],
    all_total: dict[str, float],
    output_csv: Path,
) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "scope",
                "hit_rate@20",
                "mrr",
                "recall@5",
                "recall@10",
                "recall@20",
                "ndcg@20",
                "latency_ms_avg",
                "latency_ms_p95",
                "num_queries",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "scope": "single_hop",
                "hit_rate@20": f"{single_total['hit_rate@20']:.6f}",
                "mrr": f"{single_total['mrr']:.6f}",
                "recall@5": f"{single_total['recall@5']:.6f}",
                "recall@10": f"{single_total['recall@10']:.6f}",
                "recall@20": f"{single_total['recall@20']:.6f}",
                "ndcg@20": f"{single_total['ndcg@20']:.6f}",
                "latency_ms_avg": f"{single_total['latency_ms_avg']:.3f}",
                "latency_ms_p95": f"{single_total['latency_ms_p95']:.3f}",
                "num_queries": int(single_total["num_queries"]),
            }
        )
        writer.writerow(
            {
                "scope": "multi_hop",
                "hit_rate@20": f"{multi_total['hit_rate@20']:.6f}",
                "mrr": f"{multi_total['mrr']:.6f}",
                "recall@5": f"{multi_total['recall@5']:.6f}",
                "recall@10": f"{multi_total['recall@10']:.6f}",
                "recall@20": f"{multi_total['recall@20']:.6f}",
                "ndcg@20": f"{multi_total['ndcg@20']:.6f}",
                "latency_ms_avg": f"{multi_total['latency_ms_avg']:.3f}",
                "latency_ms_p95": f"{multi_total['latency_ms_p95']:.3f}",
                "num_queries": int(multi_total["num_queries"]),
            }
        )
        writer.writerow(
            {
                "scope": "overall",
                "hit_rate@20": f"{all_total['hit_rate@20']:.6f}",
                "mrr": f"{all_total['mrr']:.6f}",
                "recall@5": f"{all_total['recall@5']:.6f}",
                "recall@10": f"{all_total['recall@10']:.6f}",
                "recall@20": f"{all_total['recall@20']:.6f}",
                "ndcg@20": f"{all_total['ndcg@20']:.6f}",
                "latency_ms_avg": f"{all_total['latency_ms_avg']:.3f}",
                "latency_ms_p95": f"{all_total['latency_ms_p95']:.3f}",
                "num_queries": int(all_total["num_queries"]),
            }
        )
    LOGGER.info("Saved summary CSV -> %s", output_csv)


def save_charts(rows: list[dict[str, Any]], report_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        LOGGER.warning("matplotlib unavailable, skip chart generation: %s", exc)
        return

    report_dir.mkdir(parents=True, exist_ok=True)
    labels = [f"{r['dataset']} ({r['split']})" for r in rows]
    hit_vals = [float(r["hit_rate@20"]) for r in rows]
    mrr_vals = [float(r["mrr"]) for r in rows]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(labels, hit_vals, color="#2f6db0")
    ax.set_ylim(0, 1.0)
    ax.set_title("Hit Rate@20 by Dataset")
    ax.set_ylabel("Hit Rate@20")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    fig.tight_layout()
    hit_path = report_dir / "hit_rate_at_20.png"
    fig.savefig(hit_path, dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(labels, mrr_vals, color="#c56b2d")
    ax.set_ylim(0, 1.0)
    ax.set_title("MRR by Dataset")
    ax.set_ylabel("MRR")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    fig.tight_layout()
    mrr_path = report_dir / "mrr.png"
    fig.savefig(mrr_path, dpi=180)
    plt.close(fig)

    # Split-level comparison chart
    single_rows = [r for r in rows if r["split"] == "single_hop"]
    multi_rows = [r for r in rows if r["split"] == "multi_hop"]
    split_labels = ["single_hop", "multi_hop"]
    split_hit = [
        sum(r["hit_rate@20"] for r in single_rows) / max(len(single_rows), 1),
        sum(r["hit_rate@20"] for r in multi_rows) / max(len(multi_rows), 1),
    ]
    split_mrr = [
        sum(r["mrr"] for r in single_rows) / max(len(single_rows), 1),
        sum(r["mrr"] for r in multi_rows) / max(len(multi_rows), 1),
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    x = [0, 1]
    width = 0.35
    ax.bar([i - width / 2 for i in x], split_hit, width=width, label="Hit Rate@20")
    ax.bar([i + width / 2 for i in x], split_mrr, width=width, label="MRR")
    ax.set_xticks(x)
    ax.set_xticklabels(split_labels)
    ax.set_ylim(0, 1.0)
    ax.set_title("Single-Hop vs Multi-Hop")
    ax.set_ylabel("Score")
    ax.legend()
    fig.tight_layout()
    split_path = report_dir / "single_vs_multi.png"
    fig.savefig(split_path, dpi=180)
    plt.close(fig)

    LOGGER.info(
        "Saved charts -> %s, %s, %s",
        hit_path,
        mrr_path,
        split_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid RAG benchmark pipeline.")
    parser.add_argument("--max-samples", type=int, default=50, help="Samples per dataset.")
    parser.add_argument(
        "--dense-backend",
        choices=["bge", "hash"],
        default="bge",
        help="Dense backend. bge=SentenceTransformer (BAAI/bge-m3), hash=offline fallback.",
    )
    parser.add_argument("--dense-model-name", default="BAAI/bge-m3")
    parser.add_argument(
        "--dense-device",
        default="auto",
        help="Dense device for bge backend: auto/cpu/cuda/cuda:0 ...",
    )
    parser.add_argument(
        "--cache-dir",
        default="data_cache",
        help="Local dataset cache directory (JSONL subsets).",
    )
    parser.add_argument(
        "--no-local-cache",
        action="store_true",
        help="Do not use local cache; try loading directly from Hugging Face.",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Force refresh local cache from remote datasets.",
    )
    parser.add_argument(
        "--report-dir",
        default="reports",
        help="Directory to save CSV reports and charts.",
    )
    parser.add_argument(
        "--no-charts",
        action="store_true",
        help="Disable PNG chart generation (CSV only).",
    )
    parser.add_argument(
        "--verbose-retrieval",
        action="store_true",
        help="Print (A)(B)(C) retrieval trace logs for each query.",
    )

    args = parser.parse_args()
    cache_dir = Path(args.cache_dir)
    prefer_local_cache = not args.no_local_cache
    report_dir = Path(args.report_dir)
    dense_device = None if args.dense_device.lower() == "auto" else args.dense_device

    single_scores: list[dict[str, float]] = []
    multi_scores: list[dict[str, float]] = []
    dataset_rows: list[dict[str, Any]] = []

    print("\n=== Single-Hop Evaluation ===")
    for dataset_key in SINGLE_HOP_DATASETS:
        score = evaluate_dataset(
            dataset_key,
            max_samples=args.max_samples,
            dense_backend=args.dense_backend,
            dense_model_name=args.dense_model_name,
            dense_device=dense_device,
            verbose_retrieval=args.verbose_retrieval,
            cache_dir=cache_dir,
            prefer_local_cache=prefer_local_cache,
            refresh_cache=args.refresh_cache,
        )
        single_scores.append(score)
        dataset_rows.append(
            {
                "split": "single_hop",
                "dataset": dataset_key,
                "hit_rate@20": score["hit_rate@20"],
                "mrr": score["mrr"],
                "recall@5": score["recall@5"],
                "recall@10": score["recall@10"],
                "recall@20": score["recall@20"],
                "ndcg@20": score["ndcg@20"],
                "latency_ms_avg": score["latency_ms_avg"],
                "latency_ms_p95": score["latency_ms_p95"],
                "num_queries": score["num_queries"],
            }
        )
        print(
            f"{dataset_key:16s} | hit_rate@20={score['hit_rate@20']:.4f} "
            f"| mrr={score['mrr']:.4f} | recall@20={score['recall@20']:.4f} "
            f"| ndcg@20={score['ndcg@20']:.4f} | lat_avg_ms={score['latency_ms_avg']:.2f} "
            f"| n={int(score['num_queries'])}"
        )

    print("\n=== Multi-Hop Evaluation ===")
    for dataset_key in MULTI_HOP_DATASETS:
        score = evaluate_dataset(
            dataset_key,
            max_samples=args.max_samples,
            dense_backend=args.dense_backend,
            dense_model_name=args.dense_model_name,
            dense_device=dense_device,
            verbose_retrieval=args.verbose_retrieval,
            cache_dir=cache_dir,
            prefer_local_cache=prefer_local_cache,
            refresh_cache=args.refresh_cache,
        )
        multi_scores.append(score)
        dataset_rows.append(
            {
                "split": "multi_hop",
                "dataset": dataset_key,
                "hit_rate@20": score["hit_rate@20"],
                "mrr": score["mrr"],
                "recall@5": score["recall@5"],
                "recall@10": score["recall@10"],
                "recall@20": score["recall@20"],
                "ndcg@20": score["ndcg@20"],
                "latency_ms_avg": score["latency_ms_avg"],
                "latency_ms_p95": score["latency_ms_p95"],
                "num_queries": score["num_queries"],
            }
        )
        print(
            f"{dataset_key:16s} | hit_rate@20={score['hit_rate@20']:.4f} "
            f"| mrr={score['mrr']:.4f} | recall@20={score['recall@20']:.4f} "
            f"| ndcg@20={score['ndcg@20']:.4f} | lat_avg_ms={score['latency_ms_avg']:.2f} "
            f"| n={int(score['num_queries'])}"
        )

    single_total = aggregate_scores(single_scores)
    multi_total = aggregate_scores(multi_scores)
    all_total = aggregate_scores(single_scores + multi_scores)

    print("\n=== Summary ===")
    print(
        f"Single-Hop | hit_rate@20={single_total['hit_rate@20']:.4f} "
        f"| mrr={single_total['mrr']:.4f} | recall@5={single_total['recall@5']:.4f} "
        f"| recall@10={single_total['recall@10']:.4f} | recall@20={single_total['recall@20']:.4f} "
        f"| ndcg@20={single_total['ndcg@20']:.4f} "
        f"| lat_avg_ms={single_total['latency_ms_avg']:.2f} "
        f"| lat_p95_ms={single_total['latency_ms_p95']:.2f} "
        f"| n={int(single_total['num_queries'])}"
    )
    print(
        f"Multi-Hop  | hit_rate@20={multi_total['hit_rate@20']:.4f} "
        f"| mrr={multi_total['mrr']:.4f} | recall@5={multi_total['recall@5']:.4f} "
        f"| recall@10={multi_total['recall@10']:.4f} | recall@20={multi_total['recall@20']:.4f} "
        f"| ndcg@20={multi_total['ndcg@20']:.4f} "
        f"| lat_avg_ms={multi_total['latency_ms_avg']:.2f} "
        f"| lat_p95_ms={multi_total['latency_ms_p95']:.2f} "
        f"| n={int(multi_total['num_queries'])}"
    )
    print(
        f"Overall    | hit_rate@20={all_total['hit_rate@20']:.4f} "
        f"| mrr={all_total['mrr']:.4f} | recall@5={all_total['recall@5']:.4f} "
        f"| recall@10={all_total['recall@10']:.4f} | recall@20={all_total['recall@20']:.4f} "
        f"| ndcg@20={all_total['ndcg@20']:.4f} "
        f"| lat_avg_ms={all_total['latency_ms_avg']:.2f} "
        f"| lat_p95_ms={all_total['latency_ms_p95']:.2f} "
        f"| n={int(all_total['num_queries'])}"
    )

    dataset_csv = report_dir / "dataset_metrics.csv"
    summary_csv = report_dir / "summary_metrics.csv"
    write_dataset_csv(dataset_rows, dataset_csv)
    write_summary_csv(single_total, multi_total, all_total, summary_csv)

    if not args.no_charts:
        save_charts(dataset_rows, report_dir)
    else:
        LOGGER.info("Chart generation disabled by --no-charts.")

    print("\n=== Report Artifacts ===")
    print(f"dataset_metrics_csv: {dataset_csv}")
    print(f"summary_metrics_csv: {summary_csv}")
    if not args.no_charts:
        print(f"hit_rate_chart: {report_dir / 'hit_rate_at_20.png'}")
        print(f"mrr_chart: {report_dir / 'mrr.png'}")
        print(f"single_vs_multi_chart: {report_dir / 'single_vs_multi.png'}")


if __name__ == "__main__":
    main()
