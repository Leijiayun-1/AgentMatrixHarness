from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
from pathlib import Path

from matrix_harness.datasets import get_dataset_adapter
from matrix_harness.frameworks import get_framework_adapter

from .contracts import DatasetLoadConfig, GuardMetrics, RunConfig, RunResult, TaskPackage, TokenUsageSummary
from .summary import compare_guard_delta, summarize_results

LOGGER = logging.getLogger(__name__)


def _load_existing_result(path: Path) -> RunResult:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["token_usage"] = TokenUsageSummary(**(payload.get("token_usage") or {}))
    guard_metrics = payload.get("guard_metrics")
    payload["guard_metrics"] = GuardMetrics(**guard_metrics) if guard_metrics else None
    return RunResult(**payload)


def _is_network_failure(result: RunResult) -> bool:
    text = "\n".join(
        str(value or "")
        for value in (result.reason, result.answer_text, result.error)
    )
    markers = (
        "APIConnectionError",
        "APITimeoutError",
        "RetryError",
        "Connection error",
        "timed out",
        "Task failed with an exception",
    )
    return not result.success and any(marker in text for marker in markers)


def _should_rerun_existing_result(result: RunResult) -> bool:
    if os.getenv("RERUN_NETWORK_FAILURES", "").lower() not in {"1", "true", "yes"}:
        return False
    return _is_network_failure(result)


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
    guard_model: str,
    guard_api_key: str | None,
    guard_base_url: str | None,
    guard_max_output_tokens: int | None,
    agent_name_prefix: str,
    http_proxy: str | None = None,
    https_proxy: str | None = None,
    brave_api_key: str | None = None,
    serper_api_key: str | None = None,
) -> list[RunResult]:
    _configure_web_environment(
        http_proxy=http_proxy,
        https_proxy=https_proxy,
        brave_api_key=brave_api_key,
        serper_api_key=serper_api_key,
    )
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
        guard_model=guard_model,
        guard_api_key=guard_api_key,
        guard_base_url=guard_base_url,
        guard_max_output_tokens=guard_max_output_tokens,
        agent_name_prefix=agent_name_prefix,
        http_proxy=http_proxy,
        https_proxy=https_proxy,
        brave_api_key=brave_api_key,
        serper_api_key=serper_api_key,
    )

    results_path = combo_dir / "results.jsonl"
    results: list[RunResult] = []
    with results_path.open("w", encoding="utf-8", buffering=1) as handle:
        for task in tasks:
            task_copy = copy.deepcopy(task)
            task_output_dir = run_root / task_copy.task_id
            task_output_dir.mkdir(parents=True, exist_ok=True)
            existing_result_path = task_output_dir / "result.json"
            if existing_result_path.exists():
                existing_result = _load_existing_result(existing_result_path)
                if not _should_rerun_existing_result(existing_result):
                    LOGGER.info(
                        "Skipping completed task=%s dataset=%s framework=%s guard=%s",
                        task_copy.task_id,
                        dataset_adapter.name,
                        framework_adapter.name,
                        guard,
                    )
                    handle.write(json.dumps(existing_result.to_json_dict(), ensure_ascii=False, default=str) + "\n")
                    results.append(existing_result)
                    continue
                LOGGER.info(
                    "Re-running network/API failed task=%s dataset=%s framework=%s guard=%s",
                    task_copy.task_id,
                    dataset_adapter.name,
                    framework_adapter.name,
                    guard,
                )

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
    guard_model: str,
    guard_api_key: str | None,
    guard_base_url: str | None,
    guard_max_output_tokens: int | None,
    agent_name_prefix: str,
    http_proxy: str | None = None,
    https_proxy: str | None = None,
    brave_api_key: str | None = None,
    serper_api_key: str | None = None,
) -> list[RunResult]:
    combo_tasks = []
    for dataset in datasets:
        dataset_dir = dataset_dirs[_normalize_dataset_key(dataset)]
        for framework in frameworks:
            for guard in guards:
                combo_tasks.append(
                    run_combo(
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
                        guard_model=guard_model,
                        guard_api_key=guard_api_key,
                        guard_base_url=guard_base_url,
                        guard_max_output_tokens=guard_max_output_tokens,
                        agent_name_prefix=agent_name_prefix,
                        http_proxy=http_proxy,
                        https_proxy=https_proxy,
                        brave_api_key=brave_api_key,
                        serper_api_key=serper_api_key,
                    )
                )

    combo_results = await asyncio.gather(*combo_tasks)
    all_results: list[RunResult] = [result for combo in combo_results for result in combo]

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


def _configure_web_environment(
    *,
    http_proxy: str | None,
    https_proxy: str | None,
    brave_api_key: str | None,
    serper_api_key: str | None,
) -> None:
    if http_proxy:
        os.environ["HTTP_PROXY"] = http_proxy
        os.environ["http_proxy"] = http_proxy
    if https_proxy:
        os.environ["HTTPS_PROXY"] = https_proxy
        os.environ["https_proxy"] = https_proxy
    if http_proxy and https_proxy:
        os.environ.setdefault("ALL_PROXY", https_proxy)
        os.environ.setdefault("all_proxy", https_proxy)
    if brave_api_key:
        os.environ["BRAVE_API_KEY"] = brave_api_key
    if serper_api_key:
        os.environ["SERPER_API_KEY"] = serper_api_key
