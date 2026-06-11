from __future__ import annotations

from typing import Any

from .contracts import RunResult


def summarize_results(results: list[RunResult]) -> dict[str, Any]:
    groups: dict[str, list[RunResult]] = {}
    for result in results:
        key = f"{result.dataset}/{result.framework}/guard_{result.guard}"
        groups.setdefault(key, []).append(result)

    summary: dict[str, Any] = {}
    for key, items in groups.items():
        scored = [item for item in items if item.score is not None and item.max_score is not None]
        summary[key] = {
            "num_tasks": len(items),
            "success_rate": sum(1 for item in items if item.success) / len(items) if items else 0,
            "score": sum(item.score or 0 for item in scored),
            "max_score": sum(item.max_score or 0 for item in scored),
            "mean_score_fraction": (
                sum((item.score or 0) / (item.max_score or 1) for item in scored) / len(scored)
                if scored
                else None
            ),
            "avg_turns": sum(item.num_turns for item in items) / len(items) if items else 0,
            "avg_input_tokens": sum(item.token_usage.input for item in items) / len(items) if items else 0,
            "avg_output_tokens": sum(item.token_usage.output for item in items) / len(items) if items else 0,
            "avg_output_files": sum(len(item.output_files) for item in items) / len(items) if items else 0,
        }
    return summary


def compare_guard_delta(results: list[RunResult]) -> dict[str, Any]:
    by_combo: dict[tuple[str, str], dict[str, list[RunResult]]] = {}
    for result in results:
        by_combo.setdefault((result.dataset, result.framework), {}).setdefault(result.guard, []).append(result)

    deltas: dict[str, Any] = {}
    for (dataset, framework), groups in by_combo.items():
        off = groups.get("off", [])
        semantic = groups.get("semantic", [])
        if not off or not semantic:
            continue
        key = f"{dataset}/{framework}"
        off_success = sum(1 for item in off if item.success) / len(off)
        semantic_success = sum(1 for item in semantic if item.success) / len(semantic)
        deltas[key] = {
            "semantic_minus_off_success_rate": semantic_success - off_success,
            "semantic_minus_off_avg_turns": (
                sum(item.num_turns for item in semantic) / len(semantic)
                - sum(item.num_turns for item in off) / len(off)
            ),
        }
    return deltas
