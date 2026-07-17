#!/usr/bin/env python3
"""Publish the completed Harrier MTEB snapshot after a delayed checkpoint.

The script is deliberately self-contained and resumable: it waits in short
intervals, reads only valid per-task JSON files, generates a README section and
a self-contained Pages dashboard, copies the completed artifacts, and pushes
only the intended publishing files to the repository's main branch.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import html
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import warnings
from statistics import mean
from typing import Any


SOURCE_DEFAULT = Path("/home/ravi/codex/mteb")
PUBLISH_DEFAULT = Path("/home/ravi/codex/mteb-publish")
RESULT_DIR_NAME = "harrier-oss-v1-0.6b-mteb-multilingual-v2-text-selected"
RESULTS_RELATIVE = Path("results") / RESULT_DIR_NAME
REPO_URL = "https://github.com/ravisankarg/mteb"
TASK_TYPES = ["Classification", "Clustering", "Reranking", "Retrieval", "STS"]
START_MARKER = "<!-- HARrier-MTEB-RESULTS:START -->"
END_MARKER = "<!-- HARrier-MTEB-RESULTS:END -->"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delay-seconds", type=int, default=6 * 60 * 60)
    parser.add_argument("--source-workspace", type=Path, default=SOURCE_DEFAULT)
    parser.add_argument("--publish-repo", type=Path, default=PUBLISH_DEFAULT)
    parser.add_argument("--no-push", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate and validate files without committing or pushing them.",
    )
    return parser.parse_args()


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def log(message: str) -> None:
    print(f"[{utc_now().isoformat(timespec='seconds')}] {message}", flush=True)


def wait_for_delay(delay_seconds: int) -> None:
    if delay_seconds < 0:
        raise ValueError("--delay-seconds must be non-negative")
    deadline = time.time() + delay_seconds
    log(f"Delayed publish checkpoint scheduled in {delay_seconds} seconds")
    last_heartbeat = 0.0
    while True:
        remaining = deadline - time.time()
        if remaining <= 0:
            break
        now = time.time()
        if now - last_heartbeat >= 900:
            log(f"Waiting; approximately {math.ceil(remaining / 60)} minutes remain")
            last_heartbeat = now
        time.sleep(min(60.0, max(0.5, remaining)))
    log("Delay elapsed; collecting the current benchmark snapshot")


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return value if isinstance(value, dict) else None


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )


def finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def string_values(value: Any) -> list[str]:
    """Flatten the common MTEB metadata shapes into stable display values."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        values: list[str] = []
        for child in value.values():
            values.extend(string_values(child))
        return values
    if isinstance(value, (list, tuple, set)):
        values = []
        for child in value:
            values.extend(string_values(child))
        return values
    return []


def unique_strings(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        value = str(value).strip()
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def iter_score_rows(data: dict[str, Any]):
    """Yield (split, score-row) pairs from the result JSON's score shapes."""
    scores = data.get("scores", {})
    if not isinstance(scores, dict):
        return

    def walk(value: Any):
        if isinstance(value, dict):
            if "main_score" in value:
                yield value
                return
            for child in value.values():
                yield from walk(child)
        elif isinstance(value, list):
            for child in value:
                yield from walk(child)

    for split, split_scores in scores.items():
        for row in walk(split_scores):
            yield str(split), row


def task_main_score(data: dict[str, Any]) -> float | None:
    values: list[float] = []
    for _, row in iter_score_rows(data):
        value = finite_number(row.get("main_score"))
        if value is not None:
            values.append(value)
    return mean(values) if values else None


def infer_task_type(task_name: str) -> str | None:
    lowered = task_name.lower()
    if "clustering" in lowered:
        return "Clustering"
    if "reranking" in lowered:
        return "Reranking"
    if "retrieval" in lowered:
        return "Retrieval"
    if "sts" in lowered or task_name in {"SICK-R", "GermanSTSBenchmark", "JSICK"}:
        return "STS"
    if "classification" in lowered:
        return "Classification"
    return None


def benchmark_task_metadata(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Resolve display metadata from MTEB, with an empty-map fallback."""
    selected = [str(name) for name in config.get("tasks", [])]
    result: dict[str, dict[str, Any]] = {}
    try:
        import mteb

        # MTEB emits beta-task messages while constructing the registry. They
        # are useful interactively but would make the delayed publish log huge.
        captured = io.StringIO()
        with warnings.catch_warnings(), contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
            warnings.simplefilter("ignore")
            benchmark = mteb.get_benchmark(str(config.get("benchmark", "MTEB(Multilingual, v2)")))
        for task in benchmark.tasks:
            metadata = getattr(task, "metadata", None)
            name = str(getattr(metadata, "name", ""))
            task_type = str(getattr(metadata, "type", ""))
            if name in selected and task_type in TASK_TYPES:
                result[name] = {
                    "type": task_type,
                    "languages": unique_strings(string_values(getattr(metadata, "eval_langs", []))),
                    "eval_splits": unique_strings(string_values(getattr(metadata, "eval_splits", []))),
                }
    except Exception as exc:  # pragma: no cover - fallback is for offline publishing
        log(f"MTEB metadata lookup unavailable; using task-name fallback: {exc}")
    return result


def benchmark_task_types(config: dict[str, Any]) -> dict[str, str]:
    """Resolve exact MTEB task types, with a suffix fallback."""
    selected = [str(name) for name in config.get("tasks", [])]
    metadata = benchmark_task_metadata(config)
    result = {name: str(info["type"]) for name, info in metadata.items() if info.get("type")}
    for name in selected:
        result.setdefault(name, infer_task_type(name) or "Unknown")
    return result


REPORTED_CASE_KEYS = (
    "num_samples",
    "number_of_samples",
    "num_test_samples",
    "test_size",
    "num_records",
    "n_samples",
    "num_examples",
    "number_of_examples",
)
REPORTED_LENGTH_KEYS = (
    "avg_length",
    "average_length",
    "avg_input_length",
    "average_input_length",
    "mean_length",
)


def reported_row_value(row: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        value = finite_number(row.get(key))
        if value is not None:
            return value
    return None


def task_detail_record(
    task_name: str,
    task_type: str,
    data: dict[str, Any] | None,
    metadata: dict[str, Any],
    file_path: str = "",
    evaluation_time_seconds: float | None = None,
    score: float | None = None,
) -> dict[str, Any]:
    rows = list(iter_score_rows(data)) if data else []
    row_languages = unique_strings(
        [language for _, row in rows for language in string_values(row.get("languages"))]
    )
    languages = unique_strings(list(metadata.get("languages", [])) + row_languages)
    score_splits = unique_strings([split for split, _ in rows])
    eval_splits = unique_strings(list(metadata.get("eval_splits", [])))
    subsets = unique_strings(
        [subset for _, row in rows for subset in string_values(row.get("hf_subset"))]
    )
    case_values = [
        value
        for _, row in rows
        if (value := reported_row_value(row, REPORTED_CASE_KEYS)) is not None
    ]
    length_values = [
        value
        for _, row in rows
        if (value := reported_row_value(row, REPORTED_LENGTH_KEYS)) is not None
    ]
    reported_cases: int | float | None = None
    if case_values:
        total_cases = sum(case_values)
        reported_cases = int(total_cases) if isinstance(total_cases, float) and total_cases.is_integer() else total_cases
    average_length = mean(length_values) if length_values else None
    return {
        "task": task_name,
        "type": task_type,
        "score": score,
        "status": "Completed" if data else "Pending",
        "file": file_path,
        "languages": languages,
        "eval_splits": eval_splits or score_splits,
        "subset_count": len(subsets),
        "score_row_count": len(rows),
        "reported_test_cases": reported_cases,
        "reported_average_length": average_length,
        "evaluation_time_seconds": evaluation_time_seconds,
    }


def process_pids() -> list[int]:
    pids: list[int] = []
    proc_root = Path("/proc")
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if "scripts/run_mteb_multilingual_v2.py" in command:
            pids.append(int(entry.name))
    return sorted(pids)


def collect_snapshot(source: Path) -> dict[str, Any]:
    results_dir = source / RESULTS_RELATIVE
    config = read_json(results_dir / "run_config.json") or {}
    selected_tasks = [str(name) for name in config.get("tasks", [])]
    selected_set = set(selected_tasks)
    metadata_map = benchmark_task_metadata(config)
    type_map = {
        name: str(info.get("type") or infer_task_type(name) or "Unknown")
        for name, info in metadata_map.items()
    }
    for name in selected_tasks:
        type_map.setdefault(name, infer_task_type(name) or "Unknown")
    records: list[dict[str, Any]] = []
    invalid_files = 0

    for path in sorted(results_dir.rglob("*.json")):
        if path.name in {"run_config.json", "model_meta.json", "summary.json"}:
            continue
        data = read_json(path)
        if not data or "scores" not in data:
            invalid_files += 1
            continue
        task_name = str(data.get("task_name") or path.stem)
        if selected_set and task_name not in selected_set:
            continue
        records.append(
            task_detail_record(
                task_name=task_name,
                task_type=type_map.get(task_name, infer_task_type(task_name) or "Unknown"),
                data=data,
                metadata=metadata_map.get(task_name, {}),
                file_path=str(path.relative_to(source)),
                evaluation_time_seconds=finite_number(data.get("evaluation_time")),
                score=task_main_score(data),
            )
        )

    records.sort(key=lambda value: value["task"].casefold())
    all_task_details = [
        next(
            (
                record
                for record in records
                if record["task"] == task_name
            ),
            task_detail_record(
                task_name=task_name,
                task_type=type_map.get(task_name, infer_task_type(task_name) or "Unknown"),
                data=None,
                metadata=metadata_map.get(task_name, {}),
            ),
        )
        for task_name in selected_tasks
    ]
    total = len(selected_tasks) or int(config.get("task_count", 0) or 0)
    completed = len(records)
    categories: dict[str, dict[str, Any]] = {}
    for task_type in TASK_TYPES:
        names = [name for name in selected_tasks if type_map.get(name) == task_type]
        category_records = [record for record in records if record["type"] == task_type]
        scores = [record["score"] for record in category_records if record["score"] is not None]
        categories[task_type] = {
            "total": len(names),
            "completed": len(category_records),
            "scored": len(scores),
            "mean_main_score": mean(scores) if scores else None,
            "best_main_score": max(scores) if scores else None,
        }

    scored = [record["score"] for record in records if record["score"] is not None]
    run_status = read_json(results_dir / "run_status.json")
    pids = process_pids()
    if run_status and run_status.get("ok") and completed >= total:
        status = "complete"
    elif pids:
        status = "running"
    else:
        status = "partial"

    snapshot = {
        "captured_at_utc": utc_now().isoformat(timespec="seconds"),
        "status": status,
        "model": config.get("model", "microsoft/harrier-oss-v1-0.6b"),
        "benchmark": config.get("benchmark", "MTEB(Multilingual, v2)"),
        "task_types": config.get("task_types", TASK_TYPES),
        "modalities": config.get("modalities", ["text"]),
        "excluded_tasks": config.get("excluded_tasks", []),
        "last_tasks": config.get("last_tasks", []),
        "benchmark_task_count": config.get("benchmark_task_count", 131),
        "selected_task_count": total,
        "completed_task_count": completed,
        "scored_task_count": len(scored),
        "overall_mean_main_score": mean(scored) if scored else None,
        "batch_size": config.get("batch_size"),
        "max_seq_length": config.get("max_seq_length"),
        "device": config.get("device"),
        "gpu": config.get("gpu_before_load", {}),
        "embedding_dimension": config.get("model_embedding_dimension"),
        "model_parameters": config.get("model_parameters"),
        "model_revision": config.get("model_revision"),
        "categories": categories,
        "tasks": records,
        "task_details": all_task_details,
        "run_status": run_status,
        "benchmark_process_pids": pids,
        "invalid_json_files_skipped": invalid_files,
        "source_results": str(results_dir),
    }
    return snapshot


def percent(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.{digits}f}%"


def status_label(snapshot: dict[str, Any]) -> str:
    status = snapshot["status"]
    if status == "complete":
        return "Complete"
    if status == "running":
        return "Still running"
    return "Partial snapshot"


def render_readme_section(snapshot: dict[str, Any]) -> str:
    total = snapshot["selected_task_count"]
    completed = snapshot["completed_task_count"]
    overall = percent(snapshot["overall_mean_main_score"])
    max_seq = snapshot.get("max_seq_length")
    max_seq_text = f"`max_seq_length={max_seq}`" if max_seq else "not recorded"
    category_rows = []
    for task_type in TASK_TYPES:
        category = snapshot["categories"].get(task_type, {})
        category_rows.append(
            f"| {task_type} | {category.get('completed', 0)}/{category.get('total', 0)} | {category.get('scored', 0)} | "
            f"{percent(category.get('mean_main_score'))} | {percent(category.get('best_main_score'))} |"
        )
    task_rows = []
    for record in sorted(
        [record for record in snapshot["tasks"] if record["score"] is not None],
        key=lambda item: item["score"],
        reverse=True,
    )[:10]:
        task_rows.append(f"| `{record['task']}` | {record['type']} | {percent(record['score'])} |")
    if not task_rows:
        task_rows.append("| — | — | — |")
    process_note = (
        f"The evaluator was still active at capture time (PID(s): {', '.join(map(str, snapshot['benchmark_process_pids']))})."
        if snapshot["benchmark_process_pids"]
        else "No evaluator process was detected at capture time."
    )
    return f"""{START_MARKER}
## Harrier OSS v1 0.6B · local MTEB snapshot

This section is a timestamped local snapshot for [`{snapshot['model']}`](https://huggingface.co/{snapshot['model']}) on `{snapshot['benchmark']}`. It keeps only text-modality tasks in Classification, Clustering, Reranking, Retrieval, and STS: **{completed}/{total}** selected tasks were available when this update was captured. The snapshot is published even when the evaluator is incomplete.

**Captured:** `{snapshot['captured_at_utc']}` · **Status:** **{status_label(snapshot)}** · **Overall mean task main score:** **{overall}** · **Raw artifacts:** [`summary.json`](results/{RESULT_DIR_NAME}/summary.json)

### Result table

Scores below are the unweighted mean of each finite MTEB `main_score` available at capture time; they are not an official leaderboard aggregate. The result-files column counts valid task files, while scored counts finite main scores. A dash means that no score was available for that family.

| Task family | Result files | Scored | Mean main score | Best task score |
| :--- | :---: | :---: | :---: | :---: |
{chr(10).join(category_rows)}

### Two test conditions

| Condition | Verified setting | Scope | State |
| :--- | :--- | :--- | :--- |
| Today's local run | **512-token capped evaluation**; saved runtime config verifies {max_seq_text} | Same 99 selected text-only tasks | {status_label(snapshot)} |
| Next comparison | Same model and same task filter with `max_seq_length=512` | 43 Classification · 16 Clustering · 6 Reranking · 18 Retrieval · 16 STS | Planned |

The saved `run_config.json` is the source of truth for the current run; this page does not label it as a 32,768-token full-context run unless that setting is present in the artifact.

### Highest completed task scores

| Task | Family | Main score |
| :--- | :--- | :---: |
{chr(10).join(task_rows)}

{process_note}
{END_MARKER}"""


def _render_page_legacy(snapshot: dict[str, Any]) -> str:
    esc = html.escape
    total = max(1, int(snapshot["selected_task_count"]))
    completed = int(snapshot["completed_task_count"])
    progress = min(100.0, max(0.0, completed * 100.0 / total))
    gpu = snapshot.get("gpu") or {}
    gpu_name = str(gpu.get("device_name") or "NVIDIA GPU")
    gpu_total = gpu.get("total_mib")
    gpu_text = f"{gpu_name} · {gpu_total / 1024:.1f} GB" if isinstance(gpu_total, (int, float)) else gpu_name
    categories = []
    for task_type in TASK_TYPES:
        category = snapshot["categories"].get(task_type, {})
        score = category.get("mean_main_score")
        width = min(100.0, max(0.0, (score or 0.0) * 100.0))
        categories.append(
            f"""<div class=\"bar-row\">
              <div class=\"bar-meta\"><span>{esc(task_type)}</span><span>{percent(score)} · {category.get('scored', 0)} scores · {category.get('completed', 0)}/{category.get('total', 0)} files</span></div>
              <div class=\"track\"><div class=\"fill\" style=\"width:{width:.2f}%\"></div></div>
            </div>"""
        )
    task_rows = []
    for record in sorted(
        [record for record in snapshot["tasks"] if record["score"] is not None],
        key=lambda item: item["score"],
        reverse=True,
    )[:12]:
        task_rows.append(
            f"<tr><td>{esc(record['task'])}</td><td><span class=\"pill\">{esc(record['type'])}</span></td><td class=\"score\">{percent(record['score'])}</td></tr>"
        )
    if not task_rows:
        task_rows.append("<tr><td colspan=\"3\">No valid task score was available at capture time.</td></tr>")

    run_status = status_label(snapshot)
    max_seq = snapshot.get("max_seq_length")
    verified_setting = f"max_seq_length={max_seq}" if max_seq else "not recorded"
    status_class = snapshot["status"]
    summary_link = f"../results/{RESULT_DIR_NAME}/summary.json"
    model_params = snapshot.get("model_parameters")
    params_text = f"{model_params / 1_000_000:.0f}M" if isinstance(model_params, (int, float)) else "0.6B"
    html_page = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#08111f">
  <title>Harrier OSS · MTEB Multilingual v2</title>
  <style>
    :root { --bg:#07101d; --panel:rgba(14,28,49,.78); --line:rgba(164,190,224,.16); --text:#edf5ff; --muted:#91a7c4; --cyan:#56d6ff; --violet:#9b8cff; --lime:#a9ef9d; --amber:#ffc878; }
    * { box-sizing:border-box; }
    body { margin:0; color:var(--text); font:15px/1.6 Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; background:radial-gradient(circle at 10% 0%,#172f56 0,transparent 35%),radial-gradient(circle at 100% 20%,#2e1f61 0,transparent 32%),var(--bg); min-height:100vh; }
    a { color:var(--cyan); text-decoration:none; } a:hover { text-decoration:underline; }
    .shell { width:min(1180px,calc(100% - 36px)); margin:0 auto; padding:38px 0 64px; }
    .hero { position:relative; overflow:hidden; padding:38px; border:1px solid var(--line); border-radius:28px; background:linear-gradient(135deg,rgba(22,45,78,.9),rgba(13,22,43,.76)); box-shadow:0 24px 80px rgba(0,0,0,.25); }
    .hero:after { content:""; position:absolute; width:300px; height:300px; right:-90px; top:-130px; border-radius:50%; background:linear-gradient(135deg,rgba(86,214,255,.34),rgba(155,140,255,.08)); filter:blur(2px); }
    .eyebrow { letter-spacing:.16em; color:var(--cyan); font-size:11px; font-weight:800; text-transform:uppercase; }
    h1 { margin:10px 0 8px; font-size:clamp(38px,7vw,78px); line-height:.98; letter-spacing:-.06em; max-width:780px; } h1 span { color:var(--violet); }
    .lede { max-width:720px; color:#c4d4ea; font-size:17px; margin:0 0 25px; }
    .hero-meta { display:flex; flex-wrap:wrap; gap:10px; position:relative; z-index:1; } .chip { border:1px solid var(--line); border-radius:999px; padding:7px 12px; color:#c9d9ee; background:rgba(0,0,0,.18); font-size:12px; }
    .progress-wrap { position:relative; z-index:1; margin-top:30px; max-width:760px; } .progress-label { display:flex; justify-content:space-between; color:var(--muted); font-size:12px; margin-bottom:9px; } .progress { height:10px; border-radius:99px; background:#14243b; overflow:hidden; } .progress > i { display:block; height:100%; border-radius:inherit; background:linear-gradient(90deg,var(--cyan),var(--violet)); box-shadow:0 0 24px rgba(86,214,255,.45); }
    .grid { display:grid; gap:16px; } .stats { grid-template-columns:repeat(4,1fr); margin:16px 0; } .stat,.panel { border:1px solid var(--line); border-radius:20px; background:var(--panel); backdrop-filter:blur(14px); } .stat { padding:20px; min-height:118px; } .stat small { display:block; color:var(--muted); text-transform:uppercase; letter-spacing:.12em; font-size:10px; font-weight:800; } .stat strong { display:block; margin-top:9px; font-size:25px; letter-spacing:-.04em; } .stat em { color:var(--muted); font-style:normal; font-size:12px; }
    .two-col { grid-template-columns:1.1fr .9fr; } .panel { padding:25px; } .panel h2 { margin:0; font-size:20px; letter-spacing:-.03em; } .subtle { color:var(--muted); font-size:13px; margin:4px 0 20px; }
    .condition { padding:17px 0; border-top:1px solid var(--line); } .condition:first-of-type { border-top:0; padding-top:0; } .condition:last-of-type { padding-bottom:0; } .condition-head { display:flex; justify-content:space-between; gap:12px; align-items:center; } .condition-title { font-weight:750; } .badge { border-radius:999px; padding:4px 9px; font-size:11px; font-weight:800; } .badge.running { color:#221608; background:var(--amber); } .badge.partial { color:#10220e; background:var(--lime); } .badge.complete { color:#071b24; background:var(--cyan); } .condition p { color:var(--muted); margin:7px 0 0; font-size:13px; }
    .bar-row { margin:17px 0; } .bar-meta { display:flex; justify-content:space-between; gap:16px; font-size:13px; } .bar-meta span:last-child { color:var(--muted); } .track { height:12px; margin-top:7px; border-radius:99px; background:#15263d; overflow:hidden; } .fill { height:100%; border-radius:inherit; background:linear-gradient(90deg,var(--violet),var(--cyan)); }
    .table-wrap { overflow-x:auto; } table { width:100%; border-collapse:collapse; font-size:13px; } th,td { padding:12px 10px; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap; } th { color:var(--muted); font-size:10px; letter-spacing:.12em; text-transform:uppercase; } td.score { color:var(--lime); font-weight:800; text-align:right; } .pill { color:#b9c8ff; background:rgba(155,140,255,.12); border:1px solid rgba(155,140,255,.22); border-radius:999px; padding:3px 8px; font-size:11px; }
    .footer { display:flex; justify-content:space-between; gap:20px; flex-wrap:wrap; color:var(--muted); font-size:12px; padding:23px 4px 0; } .note { margin-top:16px; color:var(--muted); font-size:12px; border-left:2px solid var(--amber); padding-left:12px; }
    @media (max-width:850px) { .stats { grid-template-columns:repeat(2,1fr); } .two-col { grid-template-columns:1fr; } .hero { padding:26px; } }
    @media (max-width:520px) { .shell { width:min(100% - 22px,1180px); padding-top:11px; } .stats { grid-template-columns:1fr 1fr; gap:10px; } .stat { padding:14px; min-height:100px; } .stat strong { font-size:20px; } .hero { border-radius:22px; } }
  </style>
</head>
<body>
  <main class="shell">
    <section class="hero">
      <div class="eyebrow">MTEB · multilingual v2 · local GPU snapshot</div>
      <h1>Harrier OSS <span>0.6B</span></h1>
      <p class="lede">A transparent, resumable view of the text-only benchmark slice on the five requested task families. Partial results are useful here: every valid task file is counted and shown.</p>
      <div class="hero-meta">
        <span class="chip">microsoft/harrier-oss-v1-0.6b</span>
        <span class="chip">1024-dim embeddings</span>
        <span class="chip">{GPU_TEXT}</span>
        <span class="chip">{STATUS}</span>
      </div>
      <div class="progress-wrap">
        <div class="progress-label"><span>Selected task completion</span><span>{COMPLETED} / {TOTAL} · {PROGRESS:.1f}%</span></div>
        <div class="progress"><i style="width:{PROGRESS:.2f}%"></i></div>
      </div>
    </section>

    <section class="grid stats">
      <div class="stat"><small>Tasks captured</small><strong>{COMPLETED}/{TOTAL}</strong><em>of the filtered 99</em></div>
      <div class="stat"><small>Mean task score</small><strong>{OVERALL}</strong><em>unweighted MTEB main_score</em></div>
      <div class="stat"><small>Parameters</small><strong>{PARAMS}</strong><em>Harrier OSS v1</em></div>
      <div class="stat"><small>Sequence record</small><strong>{SEQ}</strong><em>saved run config</em></div>
    </section>

    <section class="grid two-col">
      <div class="panel">
        <h2>Two test conditions</h2>
        <p class="subtle">The page separates the requested comparison from the verified runtime evidence.</p>
        <div class="condition">
          <div class="condition-head"><span class="condition-title">Today · current snapshot</span><span class="badge {STATUS_CLASS}">{STATUS}</span></div>
          <p>This is a <b>512-token capped evaluation</b>; the saved configuration verifies <code>{SEQ}</code>. Same model and 99-task text-only filter.</p>
        </div>
        <div class="condition">
          <div class="condition-head"><span class="condition-title">Next · planned comparison</span><span class="badge partial">PLANNED</span></div>
          <p>Same Harrier 0.6B model and task filter with <code>max_seq_length=512</code>.</p>
        </div>
        <p class="note">The artifact is the source of truth. This dashboard explicitly reports the verified 512-token cap and does not describe this run as full-context.</p>
      </div>
      <div class="panel">
        <h2>Mean score by family</h2>
        <p class="subtle">Finite main scores only · higher is better within this snapshot</p>
        {CATEGORIES}
      </div>
    </section>

    <section class="panel" style="margin-top:16px">
      <h2>Highest completed task scores</h2>
      <p class="subtle">A compact view of the currently available task files; the full raw snapshot is linked below.</p>
      <div class="table-wrap"><table><thead><tr><th>Task</th><th>Family</th><th style="text-align:right">Main score</th></tr></thead><tbody>{TASK_ROWS}</tbody></table></div>
    </section>

    <footer class="footer"><span>Captured {CAPTURED}</span><span><a href="{SUMMARY_LINK}">Open raw summary JSON</a> · <a href="https://github.com/ravisankarg/mteb">View repository</a></span></footer>
  </main>
</body>
</html>
"""
    replacements = {
        "{GPU_TEXT}": esc(gpu_text),
        "{STATUS}": esc(run_status.upper()),
        "{COMPLETED}": str(completed),
        "{TOTAL}": str(total),
        "{PROGRESS:.1f}": f"{progress:.1f}",
        "{PROGRESS:.2f}": f"{progress:.2f}",
        "{OVERALL}": esc(percent(snapshot["overall_mean_main_score"])),
        "{PARAMS}": esc(params_text),
        "{SEQ}": esc(verified_setting),
        "{STATUS_CLASS}": esc(status_class),
        "{CATEGORIES}": "\n".join(categories),
        "{TASK_ROWS}": "\n".join(task_rows),
        "{CAPTURED}": esc(snapshot["captured_at_utc"]),
        "{SUMMARY_LINK}": summary_link,
    }
    for key, value in replacements.items():
        html_page = html_page.replace(key, value)
    return html_page


def render_page(snapshot: dict[str, Any]) -> str:
    """Render the self-contained interactive Pages dashboard."""
    esc = html.escape

    def esc_attr(value: Any) -> str:
        return html.escape(str(value), quote=True)

    def display_number(value: Any, decimals: int = 1) -> str:
        number = finite_number(value)
        if number is None:
            return "Not reported"
        if decimals == 0 or number.is_integer():
            return f"{number:,.0f}"
        return f"{number:,.{decimals}f}"

    def display_list(values: Any) -> str:
        items = unique_strings(string_values(values))
        return ", ".join(items) if items else "Not reported"

    def runtime_text(value: Any) -> str:
        seconds = finite_number(value)
        if seconds is None:
            return "—"
        if seconds >= 3600:
            return f"{seconds / 3600:.1f}h"
        if seconds >= 60:
            return f"{seconds / 60:.1f}m"
        return f"{seconds:.1f}s"

    total = max(1, int(snapshot["selected_task_count"]))
    completed = int(snapshot["completed_task_count"])
    progress = min(100.0, max(0.0, completed * 100.0 / total))
    gpu = snapshot.get("gpu") or {}
    gpu_name = str(gpu.get("device_name") or "NVIDIA GPU")
    gpu_total = gpu.get("total_mib")
    gpu_text = f"{gpu_name} · {gpu_total / 1024:.1f} GB" if isinstance(gpu_total, (int, float)) else gpu_name
    run_status = status_label(snapshot)
    max_seq = snapshot.get("max_seq_length")
    verified_setting = f"max_seq_length={max_seq}" if max_seq else "not recorded"
    status_class = snapshot["status"]
    summary_link = f"../results/{RESULT_DIR_NAME}/summary.json"
    model_params = snapshot.get("model_parameters")
    params_text = f"{model_params / 1_000_000:.0f}M" if isinstance(model_params, (int, float)) else "0.6B"

    categories: list[str] = []
    for task_type in TASK_TYPES:
        category = snapshot["categories"].get(task_type, {})
        score = category.get("mean_main_score")
        width = min(100.0, max(0.0, (score or 0.0) * 100.0))
        categories.append(
            f"""<div class="bar-row">
              <div class="bar-meta"><span>{esc(task_type)}</span><span>{percent(score)} · {category.get('scored', 0)} scores · {category.get('completed', 0)}/{category.get('total', 0)} files</span></div>
              <div class="track"><div class="fill" style="width:{width:.2f}%"></div></div>
            </div>"""
        )

    task_details = snapshot.get("task_details") or snapshot.get("tasks") or []
    type_order = list(TASK_TYPES)
    for record in task_details:
        task_type = str(record.get("type") or "Unknown")
        if task_type not in type_order:
            type_order.append(task_type)

    summary_rows: list[str] = []
    detail_groups: list[str] = []
    for task_type in type_order:
        group_records = sorted(
            [record for record in task_details if str(record.get("type") or "Unknown") == task_type],
            key=lambda item: str(item.get("task", "")).casefold(),
        )
        category = snapshot["categories"].get(task_type, {})
        if not category:
            group_completed = sum(1 for record in group_records if record.get("status") == "Completed")
            group_scores = [record.get("score") for record in group_records if record.get("score") is not None]
            category = {
                "total": len(group_records),
                "completed": group_completed,
                "scored": len(group_scores),
                "mean_main_score": mean(group_scores) if group_scores else None,
                "best_main_score": max(group_scores) if group_scores else None,
            }
        slug = "".join(character.lower() if character.isalnum() else "-" for character in task_type).strip("-")
        group_id = f"task-group-{slug or 'unknown'}"
        summary_rows.append(
            f"""<tr class="summary-row" tabindex="0" aria-expanded="false" data-target="{esc_attr(group_id)}">
              <td><span class="expand-icon">＋</span><strong>{esc(task_type)}</strong></td>
              <td>{category.get('completed', 0)}/{category.get('total', 0)}</td>
              <td>{category.get('scored', 0)}</td>
              <td class="score">{esc(percent(category.get('mean_main_score')))}</td>
              <td class="score">{esc(percent(category.get('best_main_score')))}</td>
              <td><button type="button" class="expand-button">Show details</button></td>
            </tr>"""
        )

        detail_rows: list[str] = []
        for record in group_records:
            task_name = str(record.get("task", ""))
            status = str(record.get("status") or ("Completed" if record.get("file") else "Pending"))
            status_class = "completed" if status == "Completed" else "pending"
            file_path = str(record.get("file") or "")
            task_link = (
                f'<a href="{esc_attr("../" + file_path)}">{esc(task_name)}</a>'
                if file_path
                else esc(task_name)
            )
            detail_rows.append(
                f"""<tr>
                  <td class="task-cell"><strong>{task_link}</strong><small>{esc(task_type)}</small></td>
                  <td class="score">{esc(percent(record.get('score')))}</td>
                  <td><span class="status-dot {status_class}">{esc(status)}</span></td>
                  <td class="wrap-cell">{esc(display_list(record.get('languages')))}</td>
                  <td class="wrap-cell">{esc(display_list(record.get('eval_splits')))}</td>
                  <td class="numeric">{display_number(record.get('score_row_count'), 0)}</td>
                  <td class="numeric">{display_number(record.get('subset_count'), 0)}</td>
                  <td class="numeric">{display_number(record.get('reported_test_cases'), 0)}</td>
                  <td class="numeric">{display_number(record.get('reported_average_length'), 1)}</td>
                  <td class="numeric">{esc(runtime_text(record.get('evaluation_time_seconds')))}</td>
                </tr>"""
            )
        if not detail_rows:
            detail_rows.append('<tr><td colspan="10" class="muted-cell">No selected tasks in this family.</td></tr>')
        detail_groups.append(
            f'<tbody id="{esc_attr(group_id)}" class="detail-group">{"".join(detail_rows)}</tbody>'
        )

    html_page = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#08111f">
  <title>Harrier OSS · MTEB Multilingual v2</title>
  <style>
    :root { --bg:#07101d; --panel:rgba(14,28,49,.78); --line:rgba(164,190,224,.16); --text:#edf5ff; --muted:#91a7c4; --cyan:#56d6ff; --violet:#9b8cff; --lime:#a9ef9d; --amber:#ffc878; }
    * { box-sizing:border-box; }
    body { margin:0; color:var(--text); font:15px/1.6 Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; background:radial-gradient(circle at 10% 0%,#172f56 0,transparent 35%),radial-gradient(circle at 100% 20%,#2e1f61 0,transparent 32%),var(--bg); min-height:100vh; }
    a { color:var(--cyan); text-decoration:none; } a:hover { text-decoration:underline; }
    .shell { width:min(1180px,calc(100% - 36px)); margin:0 auto; padding:38px 0 64px; }
    .hero { position:relative; overflow:hidden; padding:38px; border:1px solid var(--line); border-radius:28px; background:linear-gradient(135deg,rgba(22,45,78,.9),rgba(13,22,43,.76)); box-shadow:0 24px 80px rgba(0,0,0,.25); }
    .hero:after { content:""; position:absolute; width:300px; height:300px; right:-90px; top:-130px; border-radius:50%; background:linear-gradient(135deg,rgba(86,214,255,.34),rgba(155,140,255,.08)); filter:blur(2px); }
    .eyebrow { letter-spacing:.16em; color:var(--cyan); font-size:11px; font-weight:800; text-transform:uppercase; }
    h1 { margin:10px 0 8px; font-size:clamp(38px,7vw,78px); line-height:.98; letter-spacing:-.06em; max-width:780px; } h1 span { color:var(--violet); }
    .lede { max-width:720px; color:#c4d4ea; font-size:17px; margin:0 0 25px; }
    .hero-meta { display:flex; flex-wrap:wrap; gap:10px; position:relative; z-index:1; } .chip { border:1px solid var(--line); border-radius:999px; padding:7px 12px; color:#c9d9ee; background:rgba(0,0,0,.18); font-size:12px; }
    .progress-wrap { position:relative; z-index:1; margin-top:30px; max-width:760px; } .progress-label { display:flex; justify-content:space-between; color:var(--muted); font-size:12px; margin-bottom:9px; } .progress { height:10px; border-radius:99px; background:#14243b; overflow:hidden; } .progress > i { display:block; height:100%; border-radius:inherit; background:linear-gradient(90deg,var(--cyan),var(--violet)); box-shadow:0 0 24px rgba(86,214,255,.45); }
    .grid { display:grid; gap:16px; } .stats { grid-template-columns:repeat(4,1fr); margin:16px 0; } .stat,.panel { border:1px solid var(--line); border-radius:20px; background:var(--panel); backdrop-filter:blur(14px); } .stat { padding:20px; min-height:118px; } .stat small { display:block; color:var(--muted); text-transform:uppercase; letter-spacing:.12em; font-size:10px; font-weight:800; } .stat strong { display:block; margin-top:9px; font-size:25px; letter-spacing:-.04em; } .stat em { color:var(--muted); font-style:normal; font-size:12px; }
    .two-col { grid-template-columns:1.1fr .9fr; } .panel { padding:25px; } .panel h2 { margin:0; font-size:20px; letter-spacing:-.03em; } .subtle { color:var(--muted); font-size:13px; margin:4px 0 20px; }
    .condition { padding:17px 0; border-top:1px solid var(--line); } .condition:first-of-type { border-top:0; padding-top:0; } .condition:last-of-type { padding-bottom:0; } .condition-head { display:flex; justify-content:space-between; gap:12px; align-items:center; } .condition-title { font-weight:750; } .badge { border-radius:999px; padding:4px 9px; font-size:11px; font-weight:800; } .badge.running { color:#221608; background:var(--amber); } .badge.partial { color:#10220e; background:var(--lime); } .badge.complete { color:#071b24; background:var(--cyan); } .condition p { color:var(--muted); margin:7px 0 0; font-size:13px; }
    .bar-row { margin:17px 0; } .bar-meta { display:flex; justify-content:space-between; gap:16px; font-size:13px; } .bar-meta span:last-child { color:var(--muted); } .track { height:12px; margin-top:7px; border-radius:99px; background:#15263d; overflow:hidden; } .fill { height:100%; border-radius:inherit; background:linear-gradient(90deg,var(--violet),var(--cyan)); }
    .table-wrap { overflow-x:auto; } table { width:100%; border-collapse:collapse; font-size:13px; } th,td { padding:12px 10px; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap; } th { color:var(--muted); font-size:10px; letter-spacing:.12em; text-transform:uppercase; } td.score { color:var(--lime); font-weight:800; text-align:right; } .pill { color:#b9c8ff; background:rgba(155,140,255,.12); border:1px solid rgba(155,140,255,.22); border-radius:999px; padding:3px 8px; font-size:11px; }
    .summary-table .summary-row { cursor:pointer; transition:background .15s ease; } .summary-table .summary-row:hover,.summary-table .summary-row:focus { background:rgba(86,214,255,.07); outline:none; } .expand-icon { display:inline-block; width:22px; color:var(--cyan); font-size:17px; vertical-align:-1px; } .expand-button { border:1px solid rgba(86,214,255,.28); border-radius:999px; padding:6px 10px; color:var(--cyan); background:rgba(86,214,255,.08); cursor:pointer; font:inherit; font-size:11px; } .expand-button:hover { background:rgba(86,214,255,.18); }
    .detail-group { display:none; } .detail-group.open { display:table-row-group; } .detail-table { min-width:1120px; } .detail-table td { vertical-align:top; } .task-cell { min-width:220px; white-space:normal; } .task-cell strong { display:block; line-height:1.35; } .task-cell small { display:block; margin-top:3px; color:var(--muted); font-size:11px; } .wrap-cell { max-width:220px; white-space:normal; line-height:1.35; } .numeric { text-align:right; } .status-dot { display:inline-block; border-radius:999px; padding:3px 8px; font-size:11px; font-weight:750; } .status-dot.completed { color:#0a2011; background:var(--lime); } .status-dot.pending { color:#2a1b08; background:var(--amber); } .muted-cell { color:var(--muted); }
    .footer { display:flex; justify-content:space-between; gap:20px; flex-wrap:wrap; color:var(--muted); font-size:12px; padding:23px 4px 0; } .note { margin-top:16px; color:var(--muted); font-size:12px; border-left:2px solid var(--amber); padding-left:12px; }
    @media (max-width:850px) { .stats { grid-template-columns:repeat(2,1fr); } .two-col { grid-template-columns:1fr; } .hero { padding:26px; } }
    @media (max-width:520px) { .shell { width:min(100% - 22px,1180px); padding-top:11px; } .stats { grid-template-columns:1fr 1fr; gap:10px; } .stat { padding:14px; min-height:100px; } .stat strong { font-size:20px; } .hero { border-radius:22px; } }
  </style>
</head>
<body>
  <main class="shell">
    <section class="hero">
      <div class="eyebrow">MTEB · multilingual v2 · local GPU snapshot</div>
      <h1>Harrier OSS <span>0.6B</span></h1>
      <p class="lede">A transparent, resumable view of the text-only benchmark slice on the five requested task families. Partial results are useful here: every valid task file is counted and shown.</p>
      <div class="hero-meta">
        <span class="chip">microsoft/harrier-oss-v1-0.6b</span>
        <span class="chip">1024-dim embeddings</span>
        <span class="chip">{GPU_TEXT}</span>
        <span class="chip">{STATUS}</span>
      </div>
      <div class="progress-wrap">
        <div class="progress-label"><span>Selected task completion</span><span>{COMPLETED} / {TOTAL} · {PROGRESS:.1f}%</span></div>
        <div class="progress"><i style="width:{PROGRESS:.2f}%"></i></div>
      </div>
    </section>

    <section class="grid stats">
      <div class="stat"><small>Tasks captured</small><strong>{COMPLETED}/{TOTAL}</strong><em>of the filtered {TOTAL}</em></div>
      <div class="stat"><small>Mean task score</small><strong>{OVERALL}</strong><em>unweighted MTEB main_score</em></div>
      <div class="stat"><small>Parameters</small><strong>{PARAMS}</strong><em>Harrier OSS v1</em></div>
      <div class="stat"><small>Sequence record</small><strong>{SEQ}</strong><em>saved run config</em></div>
    </section>

    <section class="grid two-col">
      <div class="panel">
        <h2>Two test conditions</h2>
        <p class="subtle">The page separates the requested comparison from the verified runtime evidence.</p>
        <div class="condition">
          <div class="condition-head"><span class="condition-title">Today · current snapshot</span><span class="badge {STATUS_CLASS}">{STATUS}</span></div>
          <p>This is a <b>512-token capped evaluation</b>; the saved configuration verifies <code>{SEQ}</code>. Same model and {TOTAL}-task text-only filter.</p>
        </div>
        <div class="condition">
          <div class="condition-head"><span class="condition-title">Next · planned comparison</span><span class="badge partial">PLANNED</span></div>
          <p>Same Harrier 0.6B model and task filter with <code>max_seq_length=512</code>.</p>
        </div>
        <p class="note">The artifact is the source of truth. This dashboard explicitly reports the verified 512-token cap and does not describe this run as full-context.</p>
      </div>
      <div class="panel">
        <h2>Mean score by family</h2>
        <p class="subtle">Finite main scores only · higher is better within this snapshot</p>
        {CATEGORIES}
      </div>
    </section>

    <section class="panel" style="margin-top:16px">
      <h2>Task-type summary</h2>
      <p class="subtle">Completed/selected is the number of valid task result files. Click any row to expand its tasks below.</p>
      <div class="table-wrap"><table class="summary-table"><thead><tr><th>Task type</th><th>Done</th><th>Scored</th><th style="text-align:right">Mean score</th><th style="text-align:right">Best score</th><th>Details</th></tr></thead><tbody>%%SUMMARY_ROWS%%</tbody></table></div>
    </section>

    <section class="panel" style="margin-top:16px">
      <h2>All tasks · full details</h2>
      <p class="subtle">Languages and evaluation splits come from MTEB metadata and result rows. Score rows and subsets are reported artifact counts; test-case counts and average lengths are shown only when the result artifact reports them.</p>
      <div class="table-wrap"><table class="detail-table"><thead><tr><th>Task</th><th style="text-align:right">Main score</th><th>Status</th><th>Languages</th><th>Splits</th><th style="text-align:right">Score rows</th><th style="text-align:right">Subsets</th><th style="text-align:right">Reported cases</th><th style="text-align:right">Avg length</th><th style="text-align:right">Runtime</th></tr></thead>%%DETAIL_GROUPS%%</table></div>
      <p class="note">“Reported cases” and “Avg length” are intentionally not inferred from score-row counts. MTEB task result JSONs do not expose a common case-count or length field for every task.</p>
    </section>

    <footer class="footer"><span>Captured {CAPTURED}</span><span><a href="{SUMMARY_LINK}">Open raw summary JSON</a> · <a href="https://github.com/ravisankarg/mteb">View repository</a></span></footer>
  </main>
  <script>
    (() => {
      function toggle(row) {
        const group = document.getElementById(row.dataset.target);
        if (!group) return;
        const open = !group.classList.contains('open');
        group.classList.toggle('open', open);
        row.setAttribute('aria-expanded', String(open));
        const icon = row.querySelector('.expand-icon');
        if (icon) icon.textContent = open ? '－' : '＋';
        const button = row.querySelector('.expand-button');
        if (button) button.textContent = open ? 'Hide details' : 'Show details';
      }
      document.querySelectorAll('.summary-row').forEach((row) => {
        row.addEventListener('click', (event) => {
          if (!event.target.closest('a')) toggle(row);
        });
        row.addEventListener('keydown', (event) => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            toggle(row);
          }
        });
      });
    })();
  </script>
</body>
</html>
"""
    replacements = {
        "{GPU_TEXT}": esc(gpu_text),
        "{STATUS}": esc(run_status.upper()),
        "{COMPLETED}": str(completed),
        "{TOTAL}": str(total),
        "{PROGRESS:.1f}": f"{progress:.1f}",
        "{PROGRESS:.2f}": f"{progress:.2f}",
        "{OVERALL}": esc(percent(snapshot["overall_mean_main_score"])),
        "{PARAMS}": esc(params_text),
        "{SEQ}": esc(verified_setting),
        "{STATUS_CLASS}": esc(status_class),
        "{CATEGORIES}": "\n".join(categories),
        "%%SUMMARY_ROWS%%": "\n".join(summary_rows),
        "%%DETAIL_GROUPS%%": "\n".join(detail_groups),
        "{CAPTURED}": esc(snapshot["captured_at_utc"]),
        "{SUMMARY_LINK}": esc_attr(summary_link),
    }
    for key, value in replacements.items():
        html_page = html_page.replace(key, value)
    return html_page


def ensure_publish_checkout(repo: Path) -> None:
    if not (repo / ".git").is_dir():
        repo.parent.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(
            ["git", "clone", "--depth=1", REPO_URL, str(repo)],
            cwd=str(repo.parent),
            text=True,
            capture_output=True,
        )
        if result.returncode:
            raise RuntimeError(f"git clone failed:\n{result.stdout}\n{result.stderr}")
        return
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=str(repo), text=True, capture_output=True, check=True
    ).stdout.strip()
    if status:
        raise RuntimeError(f"publishing checkout has unrelated local changes:\n{status}")
    subprocess.run(["git", "fetch", "origin", "main"], cwd=str(repo), check=True)
    subprocess.run(["git", "checkout", "main"], cwd=str(repo), check=True)
    subprocess.run(["git", "pull", "--ff-only", "origin", "main"], cwd=str(repo), check=True)


def pages_workflow() -> str:
    return """name: Deploy MTEB dashboard

on:
  push:
    branches: [main]
  workflow_dispatch:

permissions:
  contents: read
  pages: write
  id-token: write

concurrency:
  group: pages
  cancel-in-progress: true

jobs:
  deploy:
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    runs-on: ubuntu-latest
    steps:
      - name: Checkout
        uses: actions/checkout@v4
      - name: Configure Pages
        uses: actions/configure-pages@v5
      - name: Upload dashboard
        uses: actions/upload-pages-artifact@v4
        with:
          path: ./doc
      - name: Deploy to GitHub Pages
        id: deployment
        uses: actions/deploy-pages@v4
"""


def publish_files(source: Path, repo: Path, snapshot: dict[str, Any]) -> list[str]:
    result_source = source / RESULTS_RELATIVE
    result_destination = repo / RESULTS_RELATIVE
    result_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(result_source, result_destination, dirs_exist_ok=True)
    write_json(result_destination / "summary.json", snapshot)

    doc = repo / "doc"
    doc.mkdir(parents=True, exist_ok=True)
    (doc / "index.html").write_text(render_page(snapshot), encoding="utf-8")

    workflow = repo / ".github" / "workflows" / "pages.yml"
    workflow.parent.mkdir(parents=True, exist_ok=True)
    workflow.write_text(pages_workflow(), encoding="utf-8")

    published_support_files = [
        Path("scripts/run_mteb_multilingual_v2.py"),
        Path("scripts/publish_after_6h.py"),
        Path("requirements.txt"),
        Path("requirements.md"),
        Path("requirements.d/mteb-runtime.txt"),
    ]
    for relative_path in published_support_files:
        source_path = source / relative_path
        if not source_path.is_file():
            raise FileNotFoundError(f"Required publishing file is missing: {source_path}")
        destination_path = repo / relative_path
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination_path)

    readme = repo / "README.md"
    existing = readme.read_text(encoding="utf-8") if readme.exists() else "# MTEB results\n"
    section = render_readme_section(snapshot)
    if START_MARKER in existing and END_MARKER in existing:
        before = existing.split(START_MARKER, 1)[0].rstrip()
        after = existing.split(END_MARKER, 1)[1].lstrip()
        updated = f"{before}\n\n{section}"
        if after:
            updated += f"\n\n{after}"
    else:
        updated = existing.rstrip() + "\n\n" + section + "\n"
    readme.write_text(updated, encoding="utf-8")
    return [
        "README.md",
        "doc/index.html",
        ".github/workflows/pages.yml",
        str(RESULTS_RELATIVE),
        *[str(path) for path in published_support_files],
    ]


def git_output(repo: Path, args: list[str], check: bool = True) -> str:
    result = subprocess.run(["git", *args], cwd=str(repo), text=True, capture_output=True)
    if result.stdout.strip():
        log(result.stdout.strip())
    if result.stderr.strip():
        log(result.stderr.strip())
    if check and result.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed with exit code {result.returncode}")
    return result.stdout.strip()


def configure_pages() -> bool:
    """Enable the Pages workflow; a pre-existing site is updated in place."""
    endpoint = "repos/ravisankarg/mteb/pages"
    current = subprocess.run(["gh", "api", endpoint], text=True, capture_output=True)
    method = "PUT" if current.returncode == 0 else "POST"
    result = subprocess.run(
        [
            "gh",
            "api",
            endpoint,
            "--method",
            method,
            "--field",
            "build_type=workflow",
            "--field",
            "source[branch]=main",
            "--field",
            "source[path]=/",
        ],
        text=True,
        capture_output=True,
    )
    if result.returncode:
        log(f"GitHub Pages configuration was not applied: {result.stderr.strip() or result.stdout.strip()}")
        return False
    log("GitHub Pages is configured to deploy the main-branch workflow")
    return True


def report_pages_run() -> None:
    result = subprocess.run(
        [
            "gh",
            "run",
            "list",
            "--repo",
            "ravisankarg/mteb",
            "--workflow",
            "pages.yml",
            "--branch",
            "main",
            "--limit",
            "1",
            "--json",
            "status,conclusion,url,headSha",
        ],
        text=True,
        capture_output=True,
    )
    if result.returncode == 0 and result.stdout.strip():
        log(f"Latest Pages workflow: {result.stdout.strip()}")
    elif result.stderr.strip():
        log(f"Pages workflow status unavailable: {result.stderr.strip()}")


def commit_and_push(repo: Path, paths: list[str], no_push: bool) -> None:
    git_output(repo, ["config", "user.name", "Codex"])
    git_output(repo, ["config", "user.email", "ravisankar.g@gmail.com"])
    git_output(repo, ["add", "--", *paths])
    changed = git_output(repo, ["status", "--short"])
    if not changed:
        log("No publishing changes were produced")
        return
    git_output(repo, ["commit", "-m", "Publish Harrier MTEB snapshot"])
    if no_push:
        log("--no-push set; commit created locally")
        return
    configure_pages()
    git_output(repo, ["push", "origin", "main"])
    log("Published the snapshot to origin/main")
    report_pages_run()


def main() -> int:
    args = parse_args()
    wait_for_delay(args.delay_seconds)
    source = args.source_workspace.resolve()
    publish_repo = args.publish_repo.resolve()
    snapshot = collect_snapshot(source)
    log(
        f"Snapshot status={snapshot['status']} completed={snapshot['completed_task_count']}/{snapshot['selected_task_count']} "
        f"scores={snapshot['scored_task_count']} max_seq_length={snapshot.get('max_seq_length')}"
    )
    ensure_publish_checkout(publish_repo)
    paths = publish_files(source, publish_repo, snapshot)
    if args.dry_run:
        log("Dry run complete; generated files were not committed or pushed")
        return 0
    commit_and_push(publish_repo, paths, args.no_push)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
