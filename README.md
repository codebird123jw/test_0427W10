# Hybrid RAG Project (BM25 + Dense + RRF)

This project implements a modular hybrid retriever and a benchmarking pipeline.

## Implemented

- `HybridRetriever` with:
  - BM25 sparse retrieval (`Top-10`)
  - Dense vector retrieval (`Top-10`)
  - `keep_duplicates` switch
  - RRF fusion + dedup (`Top-20`)
  - Stage logs:
    - `(A) BM25`
    - `(B) Dense`
    - `(C) Final`
- `demo_phase1.py` for phase-1 functionality demo.
- `evaluate_pipeline.py` for single-hop / multi-hop benchmark framework (`Hit Rate@20`, `MRR`).

## Create Virtual Environment

```bash
python -m venv w10env --without-pip --system-site-packages
python -m pip --python .\w10env\Scripts\python.exe install -U pip
.\w10env\Scripts\python.exe -m pip install -r requirements.txt
```

## Phase-1 Demo

```bash
.\w10env\Scripts\python.exe demo_phase1.py
```

## Benchmark (Phase-2)

```bash
.\w10env\Scripts\python.exe evaluate_pipeline.py --max-samples 50 --dense-backend bge
```

Pin dense device explicitly (recommended for reproducibility):

```bash
.\w10env\Scripts\python.exe evaluate_pipeline.py --max-samples 50 --dense-backend bge --dense-device cuda
```

If remote datasets/models are unavailable, the scripts automatically fall back to synthetic samples and a local hash encoder.
Use `--verbose-retrieval` if you want to print `(A)(B)(C)` per query during evaluation.
Use `--report-dir reports` to choose where CSV and PNG artifacts are saved.
Use `--no-charts` if you want CSV outputs only.

Generated artifacts:

- `dataset_metrics.csv` (per-dataset Hit Rate@20 / MRR)
- `summary_metrics.csv` (single-hop, multi-hop, overall summary)
- `hit_rate_at_20.png`
- `mrr.png`
- `single_vs_multi.png`

`dataset_metrics.csv` and `summary_metrics.csv` now include:

- `hit_rate@20`
- `mrr`
- `recall@5`, `recall@10`, `recall@20`
- `ndcg@20`
- `latency_ms_avg`, `latency_ms_p95`

## Prefetch for Offline Runs

Download and cache BGE model + real dataset subsets once, then run offline:

```bash
.\w10env\Scripts\python.exe prefetch_assets.py --max-samples 50
.\w10env\Scripts\python.exe evaluate_pipeline.py --max-samples 50 --dense-backend bge
```

The evaluation script writes/reads local JSONL caches from `data_cache/` by default.

## One-Command Full Run

Run prefetch + full benchmark + report generation in one command:

```bash
.\w10env\Scripts\python.exe run_all.py --max-samples 50 --backends bge
```

Use GPU explicitly:

```bash
.\w10env\Scripts\python.exe run_all.py --max-samples 1000 --backends bge --dense-device cuda
```

If CUDA is unavailable, the retriever will automatically retry on CPU for `bge`.

Run both dense backends and compare:

```bash
.\w10env\Scripts\python.exe run_all.py --max-samples 50 --backends bge,hash
```

Quick CUDA check:

```bash
.\w10env\Scripts\python.exe -c "import torch; print('cuda_available=', torch.cuda.is_available()); print('cuda_device_count=', torch.cuda.device_count())"
```

Outputs are saved in timestamped folders under `runs/`, including:

- `runs/run_YYYYmmdd_HHMMSS/reports_bge/*`
- `runs/run_YYYYmmdd_HHMMSS/reports_hash/*`
- `runs/run_YYYYmmdd_HHMMSS/run_summary.json` (timings)

## Paper References (used in comments / logic)

1. Robertson, S. and Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond.
2. Cormack, Clarke, and Buettcher (SIGIR 2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.
3. Karpukhin et al. (EMNLP 2020). Dense Passage Retrieval for Open-Domain Question Answering.
4. Chen et al. (2024). BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings.
