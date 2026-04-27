from __future__ import annotations

import argparse
from pathlib import Path

from evaluate_pipeline import (
    MULTI_HOP_DATASETS,
    SINGLE_HOP_DATASETS,
    load_hf_subset,
    save_local_subset,
)


def prefetch_model(local_dir: Path) -> None:
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(repo_id="BAAI/bge-m3", local_dir=str(local_dir))
    print(f"[model] cached at: {path}")


def prefetch_datasets(cache_dir: Path, max_samples: int) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dataset_keys = SINGLE_HOP_DATASETS + MULTI_HOP_DATASETS
    for dataset_key in dataset_keys:
        samples = load_hf_subset(dataset_key, max_samples=max_samples)
        if not samples:
            print(f"[dataset] {dataset_key}: failed to load from HF")
            continue
        cache_file = cache_dir / f"{dataset_key}.jsonl"
        save_local_subset(cache_file, samples)
        print(f"[dataset] {dataset_key}: cached {len(samples)} -> {cache_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prefetch model and dataset subsets.")
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--cache-dir", default="data_cache")
    parser.add_argument("--model-dir", default="model_cache/BAAI_bge-m3")
    parser.add_argument("--skip-model", action="store_true")
    parser.add_argument("--skip-datasets", action="store_true")
    args = parser.parse_args()

    if not args.skip_model:
        prefetch_model(local_dir=Path(args.model_dir))
    if not args.skip_datasets:
        prefetch_datasets(cache_dir=Path(args.cache_dir), max_samples=args.max_samples)


if __name__ == "__main__":
    main()

