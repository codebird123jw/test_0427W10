from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def run_cmd(cmd: list[str]) -> float:
    print("\n[run]", " ".join(cmd))
    start = time.perf_counter()
    subprocess.run(cmd, check=True)
    elapsed = time.perf_counter() - start
    print(f"[done] {elapsed:.2f}s")
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="One-command full benchmark runner.")
    parser.add_argument("--max-samples", type=int, default=50, help="Samples per dataset.")
    parser.add_argument(
        "--backends",
        default="bge",
        help="Comma-separated dense backends (e.g. 'bge' or 'bge,hash').",
    )
    parser.add_argument(
        "--dense-device",
        default="auto",
        help="Dense device for bge backend: auto/cpu/cuda/cuda:0 ...",
    )
    parser.add_argument("--cache-dir", default="data_cache")
    parser.add_argument("--output-root", default="runs")
    parser.add_argument("--skip-prefetch", action="store_true")
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--no-charts", action="store_true")
    parser.add_argument("--verbose-retrieval", action="store_true")
    args = parser.parse_args()

    python_exe = sys.executable
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output_root) / f"run_{now}"
    run_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, float | str | dict[str, float]] = {
        "python": python_exe,
        "run_dir": str(run_dir),
        "timings_sec": {},
    }

    total_start = time.perf_counter()

    if not args.skip_prefetch:
        prefetch_cmd = [
            python_exe,
            "prefetch_assets.py",
            "--max-samples",
            str(args.max_samples),
            "--cache-dir",
            args.cache_dir,
        ]
        results["timings_sec"]["prefetch"] = run_cmd(prefetch_cmd)

    for backend in backends:
        report_dir = run_dir / f"reports_{backend}"
        cmd = [
            python_exe,
            "evaluate_pipeline.py",
            "--max-samples",
            str(args.max_samples),
            "--dense-backend",
            backend,
            "--dense-device",
            args.dense_device,
            "--cache-dir",
            args.cache_dir,
            "--report-dir",
            str(report_dir),
        ]
        if args.refresh_cache:
            cmd.append("--refresh-cache")
        if args.no_charts:
            cmd.append("--no-charts")
        if args.verbose_retrieval:
            cmd.append("--verbose-retrieval")
        results["timings_sec"][f"evaluate_{backend}"] = run_cmd(cmd)

    results["timings_sec"]["total"] = time.perf_counter() - total_start

    summary_path = run_dir / "run_summary.json"
    summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== All Done ===")
    print(f"Run directory: {run_dir}")
    print(f"Summary JSON:  {summary_path}")
    print(f"Total time:    {results['timings_sec']['total']:.2f}s")


if __name__ == "__main__":
    main()
