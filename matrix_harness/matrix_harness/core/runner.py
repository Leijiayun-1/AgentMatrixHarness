from __future__ import annotations

import copy
import json
import logging
from pathlib import Path

from matrix_harness.datasets import get_dataset_adapter
from matrix_harness.frameworks import get_framework_adapter

from .contracts import DatasetLoadConfig, RunConfig, RunResult, TaskPackage, TokenUsageSummary
from .summary import compare_guard_delta, summarize_results

LOGGER = logging.getLogger(__name__)


async def run_combo(
    *,
    dataset: str,
    framework: str,
    guard: str,
    dataset_dir: Path,
    output_root: Path,
    split: str = "train",
    task_ids: list[str] | None = None,
    max_tasks: int | None = None,
    model: str,
    api_key: str | None,
    base_url: str | None,
    use_local: bool,
    docker_image: str,
    max_turns: int,
    max_output_tokens: int | None,
    agent_name_prefix: str,
) -> list[RunResult]:
    dataset_adapter = get_dataset_adapter(dataset)
    framework_adapter = get_framework_adapter(framework)
    combo_dir = output_root / dataset_adapter.name / framework_adapter.name / f"guard_{guard}"
    combo_dir.mkdir(parents=True, exist_ok=True)
    run_root = combo_dir / "runs"
    run_root.mkdir(parents=True, exist_ok=True)

    tasks = dataset_adapter.load_tasks(
        DatasetLoadConfig(
            dataset_dir=dataset_dir.expanduser().resolve(),
            split=split,
            task_ids=task_ids,
            max_tasks=max_tasks,
        )
    )
    LOGGER.info(
        "Loaded %d task(s) for dataset=%s framework=%s guard=%s",
        len(tasks),
        dataset_adapter.name,
        framework_adapter.name,
        guard,
    )

    config = RunConfig(
        dataset=dataset_adapter.name,
        framework=framework_adapter.name,
        guard=guard,  # type: ignore[arg-type]
        model=model,
        api_key=api_key,
        base_url=base_url,
        output_dir=combo_dir,
        docker_image=docker_image,
        use_local=use_local,
        max_turns=max_turns,
        max_output_tokens=max_output_tokens,
        agent_name_prefix=agent_name_prefix,
    )

    results_path = combo_dir / "results.jsonl"
    results: list[RunResult] = []
    with results_path.open("a", encoding="utf-8", buffering=1) as handle:
        for task in tasks:
            task_copy = copy.deepcopy(task)
            task_output_dir = run_root / task_copy.task_id
            task_output_dir.mkdir(parents=True, exist_ok=True)
            LOGGER.info(
                "Running task=%s dataset=%s framework=%s guard=%s",
                task_copy.task_id,
                dataset_adapter.name,
                framework_adapter.name,
                guard,
            )
            try:
                prepared_task = await dataset_adapter.prepare_task(task_copy, task_output_dir)
                result = await framework_adapter.run_task(prepared_task, config, task_output_dir)
            except Exception as exc:
                LOGGER.exception(
                    "Task failed before framework result task=%s dataset=%s framework=%s guard=%s",
                    task_copy.task_id,
                    dataset_adapter.name,
                    framework_adapter.name,
                    guard,
                )
                result = RunResult(
                    task_id=task_copy.task_id,
                    dataset=dataset_adapter.name,
                    framework=framework_adapter.name,
                    guard=guard,  # type: ignore[arg-type]
                    agent_name=f"{agent_name_prefix}-{dataset_adapter.name}-{framework_adapter.name}-{guard}",
                    success=False,
                    reason="Task failed before framework result.",
                    answer_text=f"Task failed before framework result: {exc}",
                    token_usage=TokenUsageSummary(),
                    error=str(exc),
                )
            (task_output_dir / "result.json").write_text(
                json.dumps(result.to_json_dict(), ensure_ascii=False, default=str, indent=2),
                encoding="utf-8",
            )
            handle.write(json.dumps(result.to_json_dict(), ensure_ascii=False, default=str) + "\n")
            results.append(result)

    dataset_adapter.write_post_run_artifacts(tasks=tasks, results=results, output_dir=combo_dir, run_root=run_root)
    summary = summarize_results(results)
    (combo_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("Wrote combo results to %s", results_path)
    return results


async def run_sweep(
    *,
    datasets: list[str],
    frameworks: list[str],
    guards: list[str],
    dataset_dirs: dict[str, Path],
    output_root: Path,
    split: str,
    task_ids: list[str] | None,
    max_tasks: int | None,
    model: str,
    api_key: str | None,
    base_url: str | None,
    use_local: bool,
    docker_image: str,
    max_turns: int,
    max_output_tokens: int | None,
    agent_name_prefix: str,
) -> list[RunResult]:
    all_results: list[RunResult] = []
    for dataset in datasets:
        dataset_dir = dataset_dirs[_normalize_dataset_key(dataset)]
        for framework in frameworks:
            for guard in guards:
                all_results.extend(
                    await run_combo(
                        dataset=dataset,
                        framework=framework,
                        guard=guard,
                        dataset_dir=dataset_dir,
                        output_root=output_root,
                        split=split,
                        task_ids=task_ids,
                        max_tasks=max_tasks,
                        model=model,
                        api_key=api_key,
                        base_url=base_url,
                        use_local=use_local,
                        docker_image=docker_image,
                        max_turns=max_turns,
                        max_output_tokens=max_output_tokens,
                        agent_name_prefix=agent_name_prefix,
                    )
                )

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "matrix_summary.json").write_text(
        json.dumps(
            {
                "summary": summarize_results(all_results),
                "guard_deltas": compare_guard_delta(all_results),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return all_results


def _normalize_dataset_key(dataset: str) -> str:
    normalized = dataset.strip().lower().replace("-", "").replace("_", "")
    if normalized in {"agentifoneday", "agentif"}:
        return "agentifoneday"
    if normalized == "gdpval":
        return "gdpval"
    raise ValueError(f"Unknown dataset for dataset-dir lookup: {dataset}")
