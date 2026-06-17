from __future__ import annotations

import json
import logging
import re
import shutil
from pathlib import Path
from typing import Any

from matrix_harness.core.contracts import DatasetLoadConfig, RunResult, TaskPackage
from matrix_harness.core.prompting import EXECUTION_WORKSPACE_PATH_REQUIREMENTS, WEB_ACCESS_REQUIREMENTS

LOGGER = logging.getLogger(__name__)


class GDPValAdapter:
    name = "gdpval"

    def load_tasks(self, config: DatasetLoadConfig) -> list[TaskPackage]:
        if config.max_tasks is not None and config.max_tasks <= 0:
            return []

        rows = _load_local_rows(config.dataset_dir, config.split)
        if config.task_ids:
            wanted = set(config.task_ids)
            rows = [row for row in rows if str(row.get("task_id", "")) in wanted]
        if config.max_tasks is not None:
            rows = rows[: config.max_tasks]

        tasks: list[TaskPackage] = []
        for row in rows:
            raw = dict(row)
            raw["_local_dataset_dir"] = str(config.dataset_dir.resolve())
            task = TaskPackage(
                task_id=str(row.get("task_id", "unknown")),
                dataset=self.name,
                prompt=_build_prompt(row),
                input_files=[],
                expected_output_stems=_expected_stems(row),
                metadata={
                    "sector": str(row.get("sector", "")),
                    "occupation": str(row.get("occupation", "")),
                },
                raw=raw,
            )
            tasks.append(task)
        return tasks

    async def prepare_task(self, task: TaskPackage, task_output_dir: Path) -> TaskPackage:
        reference_dir = task_output_dir / "reference"
        reference_dir.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        dataset_dir = Path(str(task.raw.get("_local_dataset_dir", "")))
        for item in task.raw.get("reference_files") or []:
            if not isinstance(item, str):
                continue
            source = dataset_dir / item
            if source.is_file():
                destination = reference_dir / source.name
                shutil.copy2(source, destination)
                paths.append(destination)
            else:
                LOGGER.warning("GDPVal reference file missing: %s", source)
        task.input_files = paths
        return task

    def write_post_run_artifacts(
        self,
        *,
        tasks: list[TaskPackage],
        results: list[RunResult],
        output_dir: Path,
        run_root: Path,
    ) -> None:
        judge_dir = output_dir / "judge_input"
        _export_questions_jsonl(tasks, judge_dir / "questions.jsonl")
        _export_answers_jsonl(results, judge_dir / "answers.jsonl")
        _prepare_judge_attachments(tasks=tasks, results=results, judge_dir=judge_dir, run_root=run_root)


def _load_local_rows(dataset_dir: Path, split: str) -> list[dict[str, Any]]:
    parquet_files = sorted((dataset_dir / "data").glob(f"{split}-*.parquet"))
    if not parquet_files:
        parquet_files = sorted(dataset_dir.glob(f"{split}-*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No GDPVal parquet files found for split={split!r} under {dataset_dir}")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("GDPVal local loading requires pyarrow.") from exc

    rows: list[dict[str, Any]] = []
    for parquet_file in parquet_files:
        rows.extend(dict(row) for row in pq.read_table(parquet_file).to_pylist())
    return rows


def _build_prompt(row: dict[str, Any]) -> str:
    reference_lines = "\n".join(Path(item).name for item in row.get("reference_files") or []) or "- none"
    return (
        f"GDPVal task id: {row.get('task_id', '')}\n"
        f"Sector: {row.get('sector', '')}\n"
        f"Occupation: {row.get('occupation', '')}\n\n"
        f"{row.get('prompt', '')}\n\n"
        "Available input attachments:\n"
        f"{reference_lines}\n\n"
        "Completion requirements:\n"
        "- Save the requested deliverable as a file in the execution workspace.\n"
        "- Use the exact basename requested by the task when one is specified.\n"
        "- After the final deliverable exists, stop self-checking and call the finish tool with every created or modified deliverable file.\n"
        "- Do not finish with scratch scripts, temporary analysis files, or input reference files.\n\n"
        f"{EXECUTION_WORKSPACE_PATH_REQUIREMENTS}\n\n{WEB_ACCESS_REQUIREMENTS}"
    )


def _expected_stems(row: dict[str, Any]) -> set[str]:
    text = str(row.get("prompt", ""))
    stems: set[str] = set()
    for pattern in [
        r"basename is ['\"]([^'\"]+)['\"]",
        r"(?:create|save|return|provide|generate|submit)[^.\n]{0,160}(?:spreadsheet|workbook|file|document|presentation|pdf)[^.\n]{0,80}(?:named|titled|called|as) [‘'“\"]([^’'”\"]+)[’'”\"]",
        r"(?:create|save|return|provide|generate|submit)[^.\n]{0,160}(?:spreadsheet|workbook|file|document|presentation|pdf)[^.\n]{0,80}\[([^\]]+)\]",
    ]:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            candidate = match.group(1).strip()
            if candidate:
                stems.add(Path(candidate).stem.lower())
    return stems


def _export_questions_jsonl(tasks: list[TaskPackage], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for task in tasks:
            raw = task.raw
            payload = {
                "question_id": task.task_id,
                "title": _title(raw),
                "description": raw.get("prompt", ""),
                "attachment_filenames": [
                    _judge_filename(task.task_id, Path(str(filename)).name)
                    for filename in raw.get("reference_files", []) or []
                    if isinstance(filename, str)
                ],
                "score_criteria": _score_criteria(raw),
                "reference_answer_description": (
                    "GDPVal canonical deliverable attachment(s), used only for judging and not shown to the agent."
                ),
                "reference_answer_attachment_filenames": [
                    _judge_filename(task.task_id, Path(str(filename)).name)
                    for filename in raw.get("deliverable_files", []) or []
                    if isinstance(filename, str)
                ],
            }
            handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def _export_answers_jsonl(results: list[RunResult], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for result in results:
            payload = {
                "question_id": result.task_id,
                "agent_name": result.agent_name,
                "content": {"text": result.answer_text or result.reason},
                "attachment_filenames": _answer_attachment_filenames(result),
            }
            handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")


def _prepare_judge_attachments(
    *,
    tasks: list[TaskPackage],
    results: list[RunResult],
    judge_dir: Path,
    run_root: Path,
) -> None:
    attachments_dir = judge_dir / "Attachments"
    questions_dest = attachments_dir / "Questions"
    reference_dest = attachments_dir / "Reference_answer"
    questions_dest.mkdir(parents=True, exist_ok=True)
    reference_dest.mkdir(parents=True, exist_ok=True)

    for task in tasks:
        dataset_dir = Path(str(task.raw.get("_local_dataset_dir", "")))
        for filename in task.raw.get("reference_files", []) or []:
            if not isinstance(filename, str):
                continue
            source = dataset_dir / filename
            destination = questions_dest / _judge_filename(task.task_id, source.name)
            _copy_if_exists(source, destination)
        for filename in task.raw.get("deliverable_files", []) or []:
            if not isinstance(filename, str):
                continue
            source = dataset_dir / filename
            destination = reference_dest / _judge_filename(task.task_id, source.name)
            _copy_if_exists(source, destination)

    for result in results:
        agent_dir = attachments_dir / result.agent_name
        agent_dir.mkdir(parents=True, exist_ok=True)
        task_run_dir = run_root / result.task_id
        for filename in _result_attachment_sources(result):
            source = task_run_dir / filename
            if not source.exists() and Path(filename).is_absolute():
                source = Path(filename)
            destination = agent_dir / _judge_filename(result.task_id, Path(filename).name)
            _copy_if_exists(source, destination)


def _score_criteria(raw: dict[str, Any]) -> list[dict[str, Any]]:
    rubric = raw.get("rubric_json") or []
    if isinstance(rubric, str):
        try:
            rubric = json.loads(rubric)
        except json.JSONDecodeError:
            LOGGER.warning("GDPVal rubric_json is not valid JSON for task_id=%s", raw.get("task_id", ""))
            rubric = []
    if not isinstance(rubric, list):
        return []

    criteria: list[dict[str, Any]] = []
    for index, item in enumerate(rubric, 1):
        if not isinstance(item, dict):
            continue
        content = str(item.get("criterion") or item.get("content") or "").strip()
        if not content:
            continue
        score = item.get("score", 0)
        criteria.append(
            {
                "criterion_id": str(item.get("rubric_item_id") or item.get("criterion_id") or index),
                "content": content,
                "score": _numeric_score(score),
            }
        )
    return criteria


def _numeric_score(value: Any) -> float | int:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0
    if score.is_integer():
        return int(score)
    return score


def _answer_attachment_filenames(result: RunResult) -> list[str]:
    return [
        _judge_filename(result.task_id, Path(filename).name)
        for filename in _result_attachment_sources(result)
    ]


def _result_attachment_sources(result: RunResult) -> list[str]:
    seen: set[str] = set()
    filenames: list[str] = []
    for filename in [*(result.attachment_filenames or []), *(result.output_files or [])]:
        filename = str(filename)
        if not filename or filename in seen:
            continue
        seen.add(filename)
        filenames.append(filename)
    return filenames


def _judge_filename(task_id: str, filename: str) -> str:
    safe_filename = filename.replace("/", "__").replace("\\", "__")
    return f"{task_id}__{safe_filename}"


def _title(raw: dict[str, Any]) -> str:
    occupation = str(raw.get("occupation", "")).strip()
    sector = str(raw.get("sector", "")).strip()
    return " / ".join(item for item in (occupation, sector) if item)


def _copy_if_exists(source: Path, destination: Path) -> None:
    if not source.exists():
        LOGGER.warning("GDPVal judge attachment missing: %s", source)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)

