from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from matrix_harness.core.contracts import DatasetLoadConfig, RunResult, TaskPackage


class AgentIFOneDayAdapter:
    name = "agentifoneday"

    def load_tasks(self, config: DatasetLoadConfig) -> list[TaskPackage]:
        if config.max_tasks is not None and config.max_tasks <= 0:
            return []

        data_file = config.dataset_dir / "agentif_oneday_data" / "data.jsonl"
        if not data_file.exists():
            raise FileNotFoundError(f"AgentIF-OneDay data file not found: {data_file}")

        wanted = set(config.task_ids or [])
        tasks: list[TaskPackage] = []
        with data_file.open(encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                question_id = str(raw.get("question_id", ""))
                if wanted and question_id not in wanted:
                    continue
                attachment_filenames = [str(item) for item in raw.get("attachment_filenames", [])]
                attachment_paths = _resolve_question_attachments(config.dataset_dir, attachment_filenames)
                task = TaskPackage(
                    task_id=question_id,
                    dataset=self.name,
                    prompt=_build_prompt(raw, attachment_filenames),
                    input_files=attachment_paths,
                    expected_output_stems=_expected_stems(raw),
                    metadata={
                        "question_id": question_id,
                        "title": str(raw.get("title", "")),
                        "dataset_dir": str(config.dataset_dir),
                        "attachment_filenames": attachment_filenames,
                        "reference_answer_attachment_filenames": [
                            str(item) for item in raw.get("reference_answer_attachment_filenames", [])
                        ],
                    },
                    raw=dict(raw),
                )
                tasks.append(task)
                if config.max_tasks is not None and len(tasks) >= config.max_tasks:
                    break
        return tasks

    async def prepare_task(self, task: TaskPackage, task_output_dir: Path) -> TaskPackage:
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
        _prepare_judge_attachments(
            dataset_dir=Path(tasks[0].metadata.get("dataset_dir", "")) if tasks else Path(),
            judge_dir=judge_dir,
            tasks=tasks,
            results=results,
            run_root=run_root,
        )


def _build_prompt(raw: dict[str, Any], attachment_filenames: list[str]) -> str:
    criteria_lines = "\n".join(
        f"- ({item.get('score', 0)}) {item.get('content', '')}"
        for item in raw.get("score_criteria", [])
    ) or "- none"
    attachment_lines = "\n".join(f"- {name}" for name in attachment_filenames) or "- none"
    return (
        f"Question ID: {raw.get('question_id', '')}\n"
        f"Title: {raw.get('title', '')}\n\n"
        f"{raw.get('description', '')}\n\n"
        "Available input attachments:\n"
        f"{attachment_lines}\n\n"
        "Scoring criteria for awareness. Satisfy positive criteria and avoid negative criteria:\n"
        f"{criteria_lines}\n\n"
        "When finished, call the finish tool with every created or modified deliverable file. "
        "Use the exact filenames requested by the task whenever specified."
    )


def _expected_stems(raw: dict[str, Any]) -> set[str]:
    stems: set[str] = set()
    for filename in raw.get("reference_answer_attachment_filenames", []) or []:
        if isinstance(filename, str):
            stems.add(Path(filename).stem.lower())
    return stems


def _resolve_question_attachments(dataset_dir: Path, filenames: list[str]) -> list[Path]:
    attachment_dir = dataset_dir / "agentif_oneday_data" / "Attachments" / "Questions"
    paths: list[Path] = []
    for filename in filenames:
        path = attachment_dir / filename
        if path.exists():
            paths.append(path)
            continue
        converted_path = attachment_dir / _convert_filename(filename)
        if converted_path.exists():
            paths.append(converted_path)
    return paths


def _export_questions_jsonl(tasks: list[TaskPackage], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for task in tasks:
            raw = task.raw
            payload = {
                "question_id": task.task_id,
                "title": raw.get("title", ""),
                "description": raw.get("description", ""),
                "attachment_filenames": raw.get("attachment_filenames", []),
                "score_criteria": raw.get("score_criteria", []),
                "reference_answer_description": raw.get("reference_answer_description", ""),
                "reference_answer_attachment_filenames": raw.get("reference_answer_attachment_filenames", []),
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _export_answers_jsonl(results: list[RunResult], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for result in results:
            payload = {
                "question_id": result.task_id,
                "agent_name": result.agent_name,
                "content": {"text": result.answer_text or result.reason},
                "attachment_filenames": result.attachment_filenames,
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _prepare_judge_attachments(
    *,
    dataset_dir: Path,
    judge_dir: Path,
    tasks: list[TaskPackage],
    results: list[RunResult],
    run_root: Path,
) -> None:
    if not dataset_dir.exists():
        dataset_dir = Path("/Users/sgyk/Desktop/AgentHarness/AgentIF-OneDay")
    attachments_dir = judge_dir / "Attachments"
    questions_dest = attachments_dir / "Questions"
    reference_dest = attachments_dir / "Reference_answer"
    questions_dest.mkdir(parents=True, exist_ok=True)
    reference_dest.mkdir(parents=True, exist_ok=True)

    source_questions = dataset_dir / "agentif_oneday_data" / "Attachments" / "Questions"
    source_reference = dataset_dir / "agentif_oneday_data" / "Attachments" / "Reference_answer"
    for task in tasks:
        for filename in task.raw.get("attachment_filenames", []) or []:
            _copy_if_exists(source_questions / str(filename), questions_dest / str(filename))
        for filename in task.raw.get("reference_answer_attachment_filenames", []) or []:
            _copy_if_exists(source_reference / str(filename), reference_dest / str(filename))

    for result in results:
        agent_dir = attachments_dir / result.agent_name
        agent_dir.mkdir(parents=True, exist_ok=True)
        task_run_dir = run_root / result.task_id
        for filename in result.attachment_filenames:
            source = task_run_dir / filename
            if source.exists():
                _copy_if_exists(source, agent_dir / filename)


def _copy_if_exists(source: Path, destination: Path) -> None:
    if not source.exists():
        converted_source = source.with_name(_convert_filename(source.name))
        if converted_source.exists():
            source = converted_source
        else:
            return
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != destination.resolve():
        shutil.copy2(source, destination)


def _convert_filename(filename: str) -> str:
    if not filename or "." not in filename:
        return filename
    parts = filename.rsplit(".", 1)
    if len(parts) == 2 and parts[1] and "." not in parts[1]:
        return f"{parts[0].replace('.', '_')}.{parts[1]}"
    return filename.replace(".", "_")
