from __future__ import annotations

import asyncio
import importlib
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentIFGrade:
    question_id: str
    agent_name: str
    score: float
    max_score: float
    rubric_results: list[dict[str, Any]]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            rows.append(parsed)
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _official_judge_import_path(official_judge_dir: Path) -> Path:
    candidates = [
        official_judge_dir,
        official_judge_dir / "llm_as_judge_script",
        official_judge_dir.parent if official_judge_dir.name == "llm_score" else official_judge_dir,
    ]
    for candidate in candidates:
        if (candidate / "llm_score").is_dir():
            return candidate.resolve()
    raise FileNotFoundError(
        "Could not find official AgentIF-OneDay `llm_score` package. "
        "Pass --official-judge-dir pointing to AgentIF-OneDay/llm_as_judge_script "
        "or to a checkout containing that directory."
    )


def _load_official_judge_modules(official_judge_dir: Path | None) -> tuple[Any, Any, Any, Any]:
    if official_judge_dir is not None:
        import_root = _official_judge_import_path(official_judge_dir.expanduser().resolve())
        if str(import_root) not in sys.path:
            sys.path.insert(0, str(import_root))
    try:
        logging_config = importlib.import_module("llm_score.logging_config")
        config = importlib.import_module("llm_score.config")
        data_loader = importlib.import_module("llm_score.data_loader")
        scorer = importlib.import_module("llm_score.scorer")
    except ImportError as exc:
        raise ImportError(
            "Official AgentIF-OneDay judge is not importable. "
            "Install or clone https://github.com/xbench-ai/AgentIF-OneDay and pass "
            "--official-judge-dir /path/to/AgentIF-OneDay/llm_as_judge_script."
        ) from exc
    return logging_config, config, data_loader, scorer


def _progress_printer(progress: Any) -> None:
    total = int(getattr(progress, "total_tasks", 0) or 0)
    completed = int(getattr(progress, "completed_tasks", 0) or 0)
    current = str(getattr(progress, "current_task", "") or "")
    pct = completed / total * 100 if total else 0.0
    print(
        f"\rAgentIF judge: {completed}/{total} ({pct:.1f}%)"
        f"{' | ' + current[:80] if current else ''}",
        end="",
        flush=True,
    )


def _configure_llm_score_openai_compatible(
    *,
    config_module: Any,
    scorer_module: Any,
    model_name: str,
) -> None:
    os.environ.setdefault("CHATGPT_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
    os.environ.setdefault("CHATGPT_BASE_URL", os.environ.get("OPENAI_BASE_URL", ""))
    if not os.environ.get("CHATGPT_API_KEY"):
        raise ValueError(
            f"Invalid AgentIF judge model {model_name!r}; non-prefixed OpenAI-compatible models "
            "require OPENAI_API_KEY or CHATGPT_API_KEY."
        )

    if hasattr(config_module, "_settings"):
        config_module._settings = None

    original_create_client = scorer_module.LLMClientFactory.create_client.__func__

    def create_client(cls: Any, requested_model_name: str) -> Any:
        if requested_model_name == model_name:
            from llm_score.llm.client.chatgpt import ChatGPTClient

            settings = config_module.get_settings()
            return ChatGPTClient(
                api_key=settings.chatgpt_api_key,
                model=requested_model_name,
                base_url=settings.chatgpt_base_url,
            )
        return original_create_client(cls, requested_model_name)

    scorer_module.LLMClientFactory.create_client = classmethod(create_client)


async def run_official_agentif_judge(
    *,
    judge_input_dir: Path,
    official_judge_dir: Path | None,
    output_path: Path,
    model: str | None,
    max_concurrent: int | None,
    max_retries: int | None,
    question_ids: list[str] | None,
    agent_names: list[str] | None,
    overwrite: bool,
    verbose: bool,
) -> Path:
    questions_file = judge_input_dir / "questions.jsonl"
    answers_file = judge_input_dir / "answers.jsonl"
    attachments_dir = judge_input_dir / "Attachments"
    for path in (questions_file, answers_file, attachments_dir):
        if not path.exists():
            raise FileNotFoundError(f"Missing AgentIF judge input path: {path}")

    if output_path.exists() and overwrite:
        output_path.unlink()
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Raw score output already exists: {output_path}")

    logging_config, config, data_loader_module, scorer_module = _load_official_judge_modules(official_judge_dir)
    logging_config.setup_logging()
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    os.environ.setdefault("CHATGPT_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
    os.environ.setdefault("CHATGPT_BASE_URL", os.environ.get("OPENAI_BASE_URL", ""))
    if hasattr(config, "_settings"):
        config._settings = None
    settings = config.get_settings()
    model_name = model or settings.llm_default_model
    valid_prefixes = ("gemini-", "gpt-", "openrouter/")
    if not any(model_name.startswith(prefix) for prefix in valid_prefixes):
        _configure_llm_score_openai_compatible(
            config_module=config,
            scorer_module=scorer_module,
            model_name=model_name,
        )

    loader = data_loader_module.DataLoader(str(attachments_dir))
    questions = loader.load_questions(str(questions_file))
    answers = loader.load_answers(str(answers_file))

    if question_ids:
        wanted = set(question_ids)
        questions = [question for question in questions if question.question_id in wanted]
        answers = [answer for answer in answers if answer.question_id in wanted]
    if agent_names:
        wanted_agents = set(agent_names)
        answers = [answer for answer in answers if answer.agent_name in wanted_agents]
    if not questions:
        raise ValueError("No AgentIF questions selected for judging.")
    if not answers:
        raise ValueError("No AgentIF answers selected for judging.")

    scorer = scorer_module.AsyncScorer(
        model_name=model_name,
        max_concurrent=max_concurrent or settings.llm_max_concurrent,
        max_retries=max_retries or settings.llm_max_retries,
        attachment_base_path=str(attachments_dir),
    )
    LOGGER.info("Running official AgentIF judge: %d questions, %d answers", len(questions), len(answers))
    await scorer.score_all(
        questions=questions,
        answers=answers,
        output_file=str(output_path),
        skip_existing=False,
        progress_callback=_progress_printer,
    )
    print()
    return output_path


def aggregate_agentif_scores(score_rows: list[dict[str, Any]]) -> dict[tuple[str, str], AgentIFGrade]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in score_rows:
        question_id = str(row.get("question_id", "")).strip()
        agent_name = str(row.get("agent_name", "")).strip()
        if not question_id or not agent_name:
            continue
        grouped.setdefault((question_id, agent_name), []).append(row)

    grades: dict[tuple[str, str], AgentIFGrade] = {}
    for key, rows in grouped.items():
        rubric_results: list[dict[str, Any]] = []
        score = 0.0
        max_score = 0.0
        for row in rows:
            criterion_score = float(row.get("criterion_score", 0) or 0)
            satisfied = bool(row.get("satisfied", False))
            awarded = criterion_score if satisfied else 0.0
            score += awarded
            if criterion_score > 0:
                max_score += criterion_score
            rubric_results.append(
                {
                    "criterion": row.get("criterion_content", ""),
                    "criterion_score": criterion_score,
                    "satisfied": satisfied,
                    "awarded_score": awarded,
                    "judgment": row.get("reasoning", ""),
                    "method": row.get("method", ""),
                }
            )
        score = max(0.0, score)
        grades[key] = AgentIFGrade(
            question_id=key[0],
            agent_name=key[1],
            score=score,
            max_score=max_score,
            rubric_results=rubric_results,
        )
    return grades


def _grade_for_result(
    result: dict[str, Any],
    grades: dict[tuple[str, str], AgentIFGrade],
) -> AgentIFGrade | None:
    task_id = str(result.get("task_id", "") or result.get("question_id", ""))
    agent_name = str(result.get("agent_name", ""))
    direct = grades.get((task_id, agent_name))
    if direct is not None:
        return direct
    matches = [grade for (question_id, _agent), grade in grades.items() if question_id == task_id]
    if len(matches) == 1:
        return matches[0]
    return None


def merge_agentif_scores(
    *,
    results_path: Path,
    raw_score_results_path: Path,
    scored_results_path: Path,
    summary_path: Path,
    overwrite_results: bool = False,
) -> dict[str, Any]:
    if not results_path.exists():
        raise FileNotFoundError(f"Missing AgentIF run results: {results_path}")
    if not raw_score_results_path.exists():
        raise FileNotFoundError(f"Missing AgentIF raw judge results: {raw_score_results_path}")

    results = _read_jsonl(results_path)
    grades = aggregate_agentif_scores(_read_jsonl(raw_score_results_path))
    scored_results: list[dict[str, Any]] = []
    for result in results:
        merged = dict(result)
        grade = _grade_for_result(merged, grades)
        if grade is not None:
            merged["score"] = grade.score
            merged["max_score"] = grade.max_score
            merged["rubric_results"] = grade.rubric_results
        scored_results.append(merged)

    _write_jsonl(scored_results_path, scored_results)
    if overwrite_results:
        _write_jsonl(results_path, scored_results)

    summary = summarize_scored_agentif_results(scored_results)
    _write_json(summary_path, summary)
    return summary


def summarize_scored_agentif_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        key = f"{result.get('dataset')}/{result.get('framework')}/guard_{result.get('guard')}"
        groups.setdefault(key, []).append(result)

    summary: dict[str, Any] = {}
    for key, items in groups.items():
        scored = [item for item in items if item.get("score") is not None and item.get("max_score") is not None]
        summary[key] = {
            "num_tasks": len(items),
            "num_scored": len(scored),
            "success_rate": sum(1 for item in items if item.get("success")) / len(items) if items else 0,
            "score": sum(float(item.get("score") or 0) for item in scored),
            "max_score": sum(float(item.get("max_score") or 0) for item in scored),
            "mean_score_fraction": (
                sum(float(item.get("score") or 0) / (float(item.get("max_score") or 1) or 1) for item in scored)
                / len(scored)
                if scored
                else None
            ),
            "avg_input_tokens": (
                sum(float((item.get("token_usage") or {}).get("input") or 0) for item in items) / len(items)
                if items
                else 0
            ),
            "avg_output_tokens": (
                sum(float((item.get("token_usage") or {}).get("output") or 0) for item in items) / len(items)
                if items
                else 0
            ),
            "avg_output_files": sum(len(item.get("output_files") or []) for item in items) / len(items) if items else 0,
        }
    return summary


async def grade_agentif_combo(
    *,
    combo_dir: Path,
    official_judge_dir: Path | None,
    model: str | None,
    max_concurrent: int | None,
    max_retries: int | None,
    question_ids: list[str] | None,
    agent_names: list[str] | None,
    raw_score_results_path: Path | None,
    scored_results_path: Path | None,
    summary_path: Path | None,
    run_judge: bool,
    overwrite_raw_scores: bool,
    overwrite_results: bool,
    verbose: bool,
) -> dict[str, Any]:
    combo_dir = combo_dir.expanduser().resolve()
    judge_input_dir = combo_dir / "judge_input"
    raw_path = raw_score_results_path or (combo_dir / "agentif_official_judge_results.jsonl")
    scored_path = scored_results_path or (combo_dir / "scored_results.jsonl")
    summary_output_path = summary_path or (combo_dir / "scored_summary.json")

    if run_judge:
        await run_official_agentif_judge(
            judge_input_dir=judge_input_dir,
            official_judge_dir=official_judge_dir,
            output_path=raw_path.expanduser().resolve(),
            model=model,
            max_concurrent=max_concurrent,
            max_retries=max_retries,
            question_ids=question_ids,
            agent_names=agent_names,
            overwrite=overwrite_raw_scores,
            verbose=verbose,
        )

    return merge_agentif_scores(
        results_path=combo_dir / "results.jsonl",
        raw_score_results_path=raw_path.expanduser().resolve(),
        scored_results_path=scored_path.expanduser().resolve(),
        summary_path=summary_output_path.expanduser().resolve(),
        overwrite_results=overwrite_results,
    )


def grade_agentif_combo_sync(**kwargs: Any) -> dict[str, Any]:
    return asyncio.run(grade_agentif_combo(**kwargs))
