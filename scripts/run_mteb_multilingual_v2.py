#!/usr/bin/env python3
"""Run Microsoft's Harrier OSS model on MTEB's Multilingual v2 benchmark.

The benchmark is intentionally driven through MTEB's model registry.  That
registry supplies Harrier's task-specific instructions and uses the model's
last-token pooling implementation.  The default settings are conservative
enough for a 4 GB GPU and the MTEB result files are written one task at a time,
so a rerun with the same output directory can continue missing work.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "microsoft/harrier-oss-v1-0.6b"
DEFAULT_BENCHMARK = "MTEB(Multilingual, v2)"
DEFAULT_TASK_TYPES = ["Classification", "Clustering", "Reranking", "Retrieval", "STS"]
DEFAULT_MODALITIES = ["text"]
DEFAULT_LAST_TASKS = [
    "WikipediaRetrievalMultilingual",
    "WebLINXCandidatesReranking",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--benchmark", default=DEFAULT_BENCHMARK)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/harrier-oss-v1-0.6b-mteb-multilingual-v2-text-selected"),
    )
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--verbosity", type=int, default=1)
    parser.add_argument(
        "--task-types",
        nargs="+",
        default=DEFAULT_TASK_TYPES,
        help="Task types retained from the selected benchmark.",
    )
    parser.add_argument(
        "--modalities",
        nargs="+",
        default=DEFAULT_MODALITIES,
        help="Require exactly these modalities for a task.",
    )
    parser.add_argument(
        "--exclude-tasks",
        nargs="+",
        default=[],
        help="Exact MTEB task names to leave out of this run.",
    )
    parser.add_argument(
        "--last-tasks",
        nargs="+",
        default=DEFAULT_LAST_TASKS,
        help=(
            "Exact MTEB task names to move to the end of the selected task order "
            "in the given order."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute existing task results instead of resuming missing tasks.",
    )
    return parser.parse_args()


def configure_cache(cache_dir: Path) -> None:
    cache_dir = cache_dir.resolve()
    hf_dir = cache_dir / "huggingface"
    datasets_dir = hf_dir / "datasets"
    mteb_dir = cache_dir / "mteb"
    for path in (hf_dir, datasets_dir, mteb_dir):
        path.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(hf_dir)
    os.environ["HF_DATASETS_CACHE"] = str(datasets_dir)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_dir / "hub")
    os.environ["TRANSFORMERS_CACHE"] = str(hf_dir / "hub")
    os.environ["MTEB_CACHE"] = str(mteb_dir)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def gpu_snapshot(torch: Any, device: str) -> dict[str, Any]:
    snapshot: dict[str, Any] = {"device": device}
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in this venv; refusing to fall back to CPU.")
        index = torch.cuda.current_device()
        free_bytes, total_bytes = torch.cuda.mem_get_info(index)
        snapshot.update(
            {
                "cuda_available": True,
                "cuda_version": torch.version.cuda,
                "device_index": index,
                "device_name": torch.cuda.get_device_name(index),
                "free_mib": round(free_bytes / 2**20, 1),
                "total_mib": round(total_bytes / 2**20, 1),
            }
        )
    else:
        snapshot["cuda_available"] = bool(torch.cuda.is_available())
    return snapshot


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def select_tasks(
    benchmark: Any,
    task_types: list[str],
    modalities: list[str],
    exclude_tasks: list[str],
) -> list[Any]:
    allowed_types = {value.strip().lower() for value in task_types}
    allowed_modalities = {value.strip().lower() for value in modalities}
    excluded = {value.strip() for value in exclude_tasks}
    selected = []
    for task in benchmark.tasks:
        metadata = task.metadata
        if metadata.name in excluded:
            continue
        task_type = str(getattr(metadata, "type", "")).strip().lower()
        task_modalities = {
            str(value).strip().lower() for value in getattr(metadata, "modalities", [])
        }
        if task_type in allowed_types and task_modalities == allowed_modalities:
            selected.append(task)
    return selected


def move_tasks_to_end(tasks: list[Any], last_task_names: list[str]) -> list[Any]:
    requested = [name.strip() for name in last_task_names if name.strip()]
    if not requested:
        return tasks

    task_by_name = {task.metadata.name: task for task in tasks}
    missing = [name for name in requested if name not in task_by_name]
    if missing:
        raise RuntimeError(
            "--last-tasks names were not selected by the current filters: "
            + ", ".join(missing)
        )

    last_set = set(requested)
    remaining = [task for task in tasks if task.metadata.name not in last_set]
    return remaining + [task_by_name[name] for name in requested]


def main() -> int:
    args = parse_args()
    if args.batch_size < 1 or args.max_seq_length < 1:
        raise SystemExit("--batch-size and --max-seq-length must be positive")

    configure_cache(args.cache_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import torch

    gpu = gpu_snapshot(torch, args.device)
    print(json.dumps({"python": sys.version, "platform": platform.platform(), "gpu": gpu}, default=str), flush=True)

    import mteb

    benchmark = mteb.get_benchmark(args.benchmark)
    tasks = select_tasks(
        benchmark,
        args.task_types,
        args.modalities,
        args.exclude_tasks,
    )
    tasks = move_tasks_to_end(tasks, args.last_tasks)
    task_names = [task.metadata.name for task in tasks]
    if not tasks:
        raise RuntimeError(
            f"No tasks matched types={args.task_types} modalities={args.modalities} "
            f"in benchmark={args.benchmark}"
        )
    meta = mteb.get_model_meta(args.model, fetch_from_hf=True)
    config = {
        "model": args.model,
        "benchmark": args.benchmark,
        "task_types": args.task_types,
        "modalities": args.modalities,
        "excluded_tasks": args.exclude_tasks,
        "last_tasks": args.last_tasks,
        "benchmark_task_count": len(benchmark.tasks),
        "task_count": len(task_names),
        "tasks": task_names,
        "device": args.device,
        "batch_size": args.batch_size,
        "max_seq_length": args.max_seq_length,
        "overwrite": args.overwrite,
        "mteb_version": getattr(mteb, "__version__", "unknown"),
        "model_revision": getattr(meta, "revision", None),
        "model_embedding_dimension": getattr(meta, "embed_dim", None),
        "model_parameters": getattr(meta, "n_parameters", None),
        "gpu_before_load": gpu,
        "cache_dir": str(args.cache_dir.resolve()),
        "output_dir": str(args.output_dir.resolve()),
    }
    write_json(args.output_dir / "run_config.json", config)
    print(
        f"Benchmark: {args.benchmark} ({len(benchmark.tasks)} total -> {len(task_names)} selected tasks)",
        flush=True,
    )
    print(f"Task types: {', '.join(args.task_types)}; modalities: {', '.join(args.modalities)}", flush=True)
    if args.exclude_tasks:
        print(f"Excluded tasks: {', '.join(args.exclude_tasks)}", flush=True)
    if args.last_tasks:
        print(f"Last tasks: {', '.join(args.last_tasks)}", flush=True)
    print(f"Model: {args.model} revision={meta.revision}", flush=True)
    print(f"Settings: device={args.device} batch_size={args.batch_size} max_seq_length={args.max_seq_length}", flush=True)

    print("Loading model through MTEB's Harrier registry wrapper...", flush=True)
    model = mteb.get_model(
        args.model,
        device=args.device,
        max_seq_length=args.max_seq_length,
        model_kwargs={"dtype": "auto"},
    )
    if hasattr(model, "model"):
        print(f"SentenceTransformer max_seq_length={model.model.max_seq_length}", flush=True)
    print(json.dumps({"gpu_after_load": gpu_snapshot(torch, args.device)}, default=str), flush=True)

    evaluation = mteb.MTEB(tasks=tasks, err_logs_path=str(args.output_dir / "error_logs.txt"))
    start = time.time()
    results = evaluation.run(
        model,
        output_folder=str(args.output_dir),
        overwrite_results=args.overwrite,
        raise_error=False,
        verbosity=args.verbosity,
        encode_kwargs={"batch_size": args.batch_size, "show_progress_bar": True},
    )
    elapsed = time.time() - start
    completed = [getattr(result, "task_name", str(result)) for result in results]
    status = {
        "ok": True,
        "elapsed_seconds": round(elapsed, 2),
        "completed_result_count": len(completed),
        "completed_results": completed,
        "gpu_after_run": gpu_snapshot(torch, args.device),
    }
    write_json(args.output_dir / "run_status.json", status)
    print(json.dumps(status, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
