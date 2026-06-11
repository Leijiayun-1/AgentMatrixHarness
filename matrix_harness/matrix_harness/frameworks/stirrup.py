from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from matrix_harness.core.contracts import RunConfig, RunResult, TaskPackage, TokenUsageSummary
from matrix_harness.core.files import collect_output_files
from matrix_harness.guard import NoopGuardController, SemanticGuardController

LOGGER = logging.getLogger(__name__)


class StirrupAdapter:
    name = "stirrup"

    async def run_task(self, task: TaskPackage, config: RunConfig, task_output_dir: Path) -> RunResult:
        if config.guard == "off":
            return await self._run_baseline(task, config, task_output_dir)
        if config.guard == "semantic":
            return await self._run_guarded(task, config, task_output_dir)
        raise ValueError(f"Unsupported guard mode for StirrupAdapter: {config.guard}")

    async def _run_baseline(self, task: TaskPackage, config: RunConfig, task_output_dir: Path) -> RunResult:
        _client, agent = _build_stirrup_agent(config)
        recovered_output_files: list[str] = []
        try:
            async with agent.session(
                output_dir=task_output_dir,
                input_files=[str(path) for path in task.input_files] or None,
                cache_on_interrupt=False,
            ) as session:
                _make_stirrup_logger_tolerant(session)
                finish_params, history, metadata = await session.run(task.prompt)
                if finish_params is None:
                    recovered_output_files = await _recover_candidate_output_files(session, task, task_output_dir)
                    if recovered_output_files:
                        metadata.setdefault("_output_recovery", []).append(
                            {"reason": "no_finish_tool_called", "files": recovered_output_files}
                        )

            _write_jsonl(task_output_dir / "trajectory.jsonl", _history_to_records(history))
            (task_output_dir / "framework_metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, default=str, indent=2),
                encoding="utf-8",
            )
            output_files = collect_output_files(task_output_dir)
            reason = _finish_reason(finish_params, recovered_output_files)
            return RunResult(
                task_id=task.task_id,
                dataset=task.dataset,
                framework=self.name,
                guard=config.guard,
                agent_name=f"{config.agent_name_prefix}-{task.dataset}-stirrup-off",
                success=finish_params is not None or bool(recovered_output_files),
                reason=reason,
                answer_text=_build_answer_text(reason=reason, output_files=output_files),
                output_files=output_files,
                attachment_filenames=output_files,
                token_usage=_sum_token_usage(metadata.get("token_usage", [])),
                num_turns=len(history or []),
            )
        except Exception as exc:
            LOGGER.exception("Stirrup baseline failed for task %s", task.task_id)
            output_files = collect_output_files(task_output_dir)
            return RunResult(
                task_id=task.task_id,
                dataset=task.dataset,
                framework=self.name,
                guard=config.guard,
                agent_name=f"{config.agent_name_prefix}-{task.dataset}-stirrup-off",
                success=False,
                reason="Task failed with an exception.",
                answer_text=f"Task failed with an exception: {exc}",
                output_files=output_files,
                attachment_filenames=output_files,
                error=str(exc),
            )

    async def _run_guarded(self, task: TaskPackage, config: RunConfig, task_output_dir: Path) -> RunResult:
        _client, agent = _build_stirrup_agent(config)
        _require_controlled_step_api(agent)
        guard = await SemanticGuardController.create(task, max_turns=config.max_turns)
        recovered_output_files: list[str] = []
        trajectory_records: list[dict[str, Any]] = []
        token_usage = TokenUsageSummary()
        finish_params: Any = None
        reason = "No finish tool called"
        turns_run = 0
        total_tool_calls = 0
        run_metadata: dict[str, list[Any]] = {}

        try:
            async with agent.session(
                output_dir=task_output_dir,
                input_files=[str(path) for path in task.input_files] or None,
                cache_on_interrupt=False,
            ) as session:
                _make_stirrup_logger_tolerant(session)
                messages = _build_initial_messages(session, task.prompt)

                for turn in range(1, config.max_turns + 1):
                    turns_run = turn
                    patch_text, _is_checkpoint = await guard.before_turn(turn)
                    if patch_text:
                        messages.append(_user_message(patch_text))
                    finalization_prompt = _build_finalization_prompt(task, turn=turn, max_turns=config.max_turns)
                    if finalization_prompt:
                        messages.append(_user_message(finalization_prompt))

                    messages, compaction_event = await _summarize_messages_for_model(session, messages)
                    if compaction_event:
                        compaction_event["turn"] = turn
                        run_metadata.setdefault("_context_compaction", []).append(compaction_event)

                    step_result = await session.step(messages, run_metadata, turn=turn, max_turns=config.max_turns)
                    assistant_message, tool_messages, finish_params, finish_attempts = _normalize_step_result(step_result)
                    token_usage = _add_message_usage(token_usage, assistant_message)
                    total_tool_calls += len(tool_messages)
                    _update_stirrup_progress(
                        session,
                        turn=turn,
                        total_tool_calls=total_tool_calls,
                        token_usage=token_usage,
                    )
                    messages.extend([assistant_message, *tool_messages])
                    trajectory_records.extend(_messages_to_records([assistant_message, *tool_messages], turn=turn))

                    await guard.after_turn(
                        turn=turn,
                        assistant_text=_content_to_text(getattr(assistant_message, "content", "")),
                        tool_results=[
                            {
                                "tool_name": getattr(tool_message, "name", None) or "unknown_tool",
                                "content": _content_to_text(getattr(tool_message, "content", "")),
                                "success": getattr(tool_message, "success", None),
                                "metadata": {
                                    "tool_call_id": getattr(tool_message, "tool_call_id", None),
                                    "args_was_valid": getattr(tool_message, "args_was_valid", None),
                                },
                            }
                            for tool_message in tool_messages
                        ],
                        runtime_signals=[
                            {
                                "name": "env.output_dir",
                                "value": str(task_output_dir),
                                "source": "runtime",
                                "reason": "experiment task output directory",
                            }
                        ],
                        finish_attempt=_normalize_finish_attempt(finish_attempts),
                    )
                    guard.save(task_output_dir)

                    if finish_params:
                        reason = getattr(finish_params, "reason", "Finished")
                        break

                if finish_params is None:
                    recovered_output_files = await _recover_candidate_output_files(session, task, task_output_dir)
                    if recovered_output_files:
                        reason = "Recovered candidate deliverable after max turns without finish tool."
                        run_metadata.setdefault("_output_recovery", []).append(
                            {"reason": "no_finish_tool_called", "files": recovered_output_files}
                        )

                _sync_stirrup_session_finish_state(session, finish_params, run_metadata)

            _write_jsonl(task_output_dir / "trajectory.jsonl", trajectory_records)
            (task_output_dir / "guard_metadata.json").write_text(
                json.dumps(run_metadata, ensure_ascii=False, default=str, indent=2),
                encoding="utf-8",
            )
            output_files = collect_output_files(task_output_dir)
            return RunResult(
                task_id=task.task_id,
                dataset=task.dataset,
                framework=self.name,
                guard=config.guard,
                agent_name=f"{config.agent_name_prefix}-{task.dataset}-stirrup-semantic",
                success=finish_params is not None or bool(recovered_output_files),
                reason=reason,
                answer_text=_build_answer_text(reason=reason, output_files=output_files),
                output_files=output_files,
                attachment_filenames=output_files,
                token_usage=token_usage,
                num_turns=turns_run,
                guard_metrics=guard.metrics(),
            )
        except Exception as exc:
            LOGGER.exception("Stirrup guarded failed for task %s", task.task_id)
            try:
                guard.save(task_output_dir)
            except Exception:
                pass
            if trajectory_records:
                _write_jsonl(task_output_dir / "trajectory.jsonl", trajectory_records)
            output_files = collect_output_files(task_output_dir)
            return RunResult(
                task_id=task.task_id,
                dataset=task.dataset,
                framework=self.name,
                guard=config.guard,
                agent_name=f"{config.agent_name_prefix}-{task.dataset}-stirrup-semantic",
                success=False,
                reason="Task failed with an exception.",
                answer_text=f"Task failed with an exception: {exc}",
                output_files=output_files,
                attachment_filenames=output_files,
                token_usage=token_usage,
                guard_metrics=guard.metrics(),
                error=str(exc),
            )


def _build_stirrup_agent(config: RunConfig) -> tuple[Any, Any]:
    try:
        from stirrup.clients.chat_completions_client import ChatCompletionsClient
        from stirrup.core.agent import Agent
        from stirrup.tools.finish import SIMPLE_FINISH_TOOL
        from stirrup.tools.web import WebToolProvider
    except ImportError as exc:
        raise ImportError("Stirrup is not installed. Install Stirrup before running this adapter.") from exc

    client_kwargs: dict[str, Any] = {
        "model": config.model,
        "api_key": config.api_key,
        "base_url": config.base_url,
    }
    if config.max_output_tokens is not None:
        client_kwargs["max_tokens"] = config.max_output_tokens
    client = ChatCompletionsClient(**client_kwargs)
    exec_provider = _build_exec_provider(config)
    agent = Agent(
        client=client,
        name=f"{config.agent_name_prefix}-{config.dataset}-{config.framework}-{config.guard}",
        tools=[exec_provider, WebToolProvider()],
        finish_tool=SIMPLE_FINISH_TOOL,
    )
    return client, agent


def _build_exec_provider(config: RunConfig) -> Any:
    if config.use_local:
        from stirrup.tools.code_backends.local import LocalCodeExecToolProvider

        return LocalCodeExecToolProvider()
    from stirrup.tools.code_backends.docker import DockerCodeExecToolProvider

    return DockerCodeExecToolProvider.from_image(config.docker_image)


def _require_controlled_step_api(agent: Any) -> None:
    missing = [name for name in ("session", "step", "_build_system_prompt") if not hasattr(agent, name)]
    if missing:
        raise RuntimeError(
            "This Stirrup version does not expose the controlled per-turn API required for semantic guard mode. "
            f"Missing: {missing}."
        )


def _build_initial_messages(session: Any, prompt: str) -> list[Any]:
    from stirrup.core.models import SystemMessage, UserMessage

    return [SystemMessage(content=session._build_system_prompt()), UserMessage(content=prompt)]


def _user_message(content: str) -> Any:
    from stirrup.core.models import UserMessage

    return UserMessage(content=content)


def _normalize_step_result(step_result: Any) -> tuple[Any, list[Any], Any, Any]:
    if not isinstance(step_result, tuple):
        raise TypeError(f"Expected Stirrup step() to return a tuple, got {type(step_result).__name__}")
    if len(step_result) == 3:
        assistant_message, tool_messages, finish_params = step_result
        return assistant_message, tool_messages, finish_params, None
    if len(step_result) == 4:
        assistant_message, tool_messages, finish_params, finish_attempts = step_result
        return assistant_message, tool_messages, finish_params, finish_attempts
    raise ValueError(f"Unsupported Stirrup step() return length: {len(step_result)}")


def _normalize_finish_attempt(finish_attempts: Any) -> dict[str, Any] | None:
    if not finish_attempts:
        return None
    latest = finish_attempts[-1] if isinstance(finish_attempts, list) else finish_attempts
    if isinstance(latest, dict):
        return latest
    if hasattr(latest, "model_dump"):
        return latest.model_dump()
    return {"status": "unknown", "raw": repr(latest)}


def _make_stirrup_logger_tolerant(session: Any) -> None:
    logger = getattr(session, "_logger", None)
    if logger is None or getattr(logger, "_matrix_json_tolerant", False):
        return
    original = getattr(logger, "assistant_message", None)
    if not callable(original):
        return

    def assistant_message_with_json_tolerance(*args: Any, **kwargs: Any) -> Any:
        try:
            return original(*args, **kwargs)
        except json.JSONDecodeError as exc:
            LOGGER.warning("Suppressed Stirrup logger JSON rendering error: %s", exc)
            return None

    logger.assistant_message = assistant_message_with_json_tolerance
    logger._matrix_json_tolerant = True


def _update_stirrup_progress(session: Any, *, turn: int, total_tool_calls: int, token_usage: TokenUsageSummary) -> None:
    logger = getattr(session, "_logger", None)
    on_step = getattr(logger, "on_step", None)
    if callable(on_step):
        on_step(turn, total_tool_calls, token_usage.input, token_usage.output)


def _sync_stirrup_session_finish_state(session: Any, finish_params: Any, run_metadata: dict[str, list[Any]]) -> None:
    session._last_finish_params = finish_params
    session._last_run_metadata = run_metadata


def _finish_reason(finish_params: Any, recovered_output_files: list[str]) -> str:
    if finish_params:
        return getattr(finish_params, "reason", "Finished")
    if recovered_output_files:
        return "Recovered candidate deliverable after max turns without finish tool."
    return "No finish tool called"


def _build_finalization_prompt(task: TaskPackage, *, turn: int, max_turns: int) -> str | None:
    turns_remaining = max_turns - turn + 1
    if turns_remaining not in {5, 3, 1}:
        return None
    expected = ", ".join(sorted(task.expected_output_stems))
    expected_line = f"Expected final deliverable hint: {expected}." if expected else "Use the final deliverable requested by the task."
    return (
        "<finalization_deadline>\n"
        f"You have {turns_remaining} turn(s) remaining before the experiment stops.\n"
        f"{expected_line}\n"
        "If a final or near-final deliverable already exists, do not continue exploratory validation. "
        "Rename/copy it to the required final filename if needed, then call the finish tool with that file path. "
        "If no deliverable exists yet, create it now and call finish on the next assistant turn.\n"
        "</finalization_deadline>"
    )


async def _recover_candidate_output_files(session: Any, task: TaskPackage, task_output_dir: Path) -> list[str]:
    exec_env = _get_session_exec_env()
    if exec_env is None or not hasattr(exec_env, "list_files") or not hasattr(exec_env, "save_output_files"):
        return []
    try:
        workspace_files = await exec_env.list_files("")
    except Exception as exc:
        LOGGER.debug("Could not list execution workspace for output recovery: %s", exc)
        return []
    candidates = _rank_candidate_output_files(workspace_files, task)
    if not candidates:
        return []
    try:
        result = await exec_env.save_output_files(candidates, task_output_dir, dest_env=None)
    except Exception as exc:
        LOGGER.debug("Could not recover candidate output files: %s", exc)
        return []
    return [str(Path(item.output_path).relative_to(task_output_dir)) for item in getattr(result, "saved", [])]


def _get_session_exec_env() -> Any | None:
    try:
        from stirrup.core.agent import _SESSION_STATE

        state = _SESSION_STATE.get(None)
    except Exception:
        return None
    return getattr(state, "exec_env", None) if state else None


def _rank_candidate_output_files(workspace_files: list[str], task: TaskPackage) -> list[str]:
    input_names = {path.name for path in task.input_files}
    deliverable_exts = {
        ".xlsx",
        ".xls",
        ".xlsm",
        ".docx",
        ".pptx",
        ".pdf",
        ".csv",
        ".txt",
        ".md",
        ".json",
        ".zip",
        ".png",
        ".jpg",
        ".jpeg",
        ".ipynb",
        ".py",
        ".yaml",
        ".yml",
    }
    scratch_exts = {".py", ".json", ".txt", ".md", ".yaml", ".yml"}
    candidates: list[tuple[int, str]] = []
    for path_text in workspace_files:
        path = Path(path_text)
        if path.name in input_names or path.name.startswith("."):
            continue
        suffix = path.suffix.lower()
        if suffix not in deliverable_exts:
            continue
        stem = path.stem.lower()
        if suffix in scratch_exts and not any(expected in stem for expected in task.expected_output_stems):
            continue
        score = 0
        if stem in task.expected_output_stems:
            score += 100
        if any(expected in stem for expected in task.expected_output_stems):
            score += 50
        if "corrected" in stem or "final" in stem:
            score += 15
        if "sample" in stem or "deliverable" in stem or "output" in stem or "answer" in stem:
            score += 10
        if "reference" in stem or "scratch" in stem:
            score -= 40
        if suffix in {".xlsx", ".xls", ".xlsm", ".docx", ".pptx", ".pdf"}:
            score += 8
        candidates.append((score, path_text))

    candidates.sort(key=lambda item: (-item[0], item[1]))
    if not candidates:
        return []
    best_score = candidates[0][0]
    return [path for score, path in candidates if score == best_score and score > 0][:3]


async def _summarize_messages_for_model(
    session: Any,
    messages: list[Any],
    *,
    char_threshold: int = 80_000,
    hard_budget: int = 100_000,
) -> tuple[list[Any], dict[str, Any] | None]:
    before_size = _estimate_messages_size(messages)
    if before_size <= char_threshold:
        return messages, None
    try:
        summarized = await session.summarize_messages(messages)
        after_size = _estimate_messages_size(summarized)
        event = {
            "kind": "stirrup_summarize_messages",
            "before_chars": before_size,
            "after_chars": after_size,
            "messages_before": len(messages),
            "messages_after": len(summarized),
        }
        if after_size <= hard_budget:
            return summarized, event
        fallback, fallback_event = _compact_messages_for_model(summarized, char_budget=hard_budget, tail_budget=65_000)
        event["fallback"] = fallback_event
        return fallback, event
    except Exception as exc:
        fallback, fallback_event = _compact_messages_for_model(messages, char_budget=char_threshold, tail_budget=52_000)
        fallback_event = fallback_event or {
            "before_chars": before_size,
            "after_chars": _estimate_messages_size(fallback),
            "messages_before": len(messages),
            "messages_after": len(fallback),
        }
        fallback_event["kind"] = "hard_compact_after_stirrup_summary_failure"
        fallback_event["stirrup_error"] = str(exc)
        return fallback, fallback_event


def _compact_messages_for_model(messages: list[Any], *, char_budget: int, tail_budget: int) -> tuple[list[Any], dict[str, Any] | None]:
    before_size = _estimate_messages_size(messages)
    if before_size <= char_budget:
        return messages, None
    trimmed = [_trim_message_for_context(message) for message in messages]
    trimmed_size = _estimate_messages_size(trimmed)
    if trimmed_size <= char_budget:
        return trimmed, {
            "kind": "trim_large_message_fields",
            "before_chars": before_size,
            "after_chars": trimmed_size,
            "messages_before": len(messages),
            "messages_after": len(trimmed),
        }
    head = trimmed[:2]
    body = trimmed[2:]
    tail = _select_recent_tail(body, tail_budget)
    omitted = body[: max(0, len(body) - len(tail))]
    summary = _user_message(_build_compaction_summary(omitted))
    compacted = [*head, summary, *tail]
    while len(tail) > 1 and _estimate_messages_size(compacted) > char_budget:
        tail = tail[1:]
        while tail and getattr(tail[0], "role", None) == "tool":
            tail = tail[1:]
        omitted = body[: max(0, len(body) - len(tail))]
        summary = _user_message(_build_compaction_summary(omitted))
        compacted = [*head, summary, *tail]
    return compacted, {
        "kind": "compact_history",
        "before_chars": before_size,
        "after_chars": _estimate_messages_size(compacted),
        "messages_before": len(messages),
        "messages_after": len(compacted),
        "omitted_messages": len(omitted),
    }


def _select_recent_tail(messages: list[Any], char_budget: int) -> list[Any]:
    selected: list[Any] = []
    for message in reversed(messages):
        candidate = [message, *selected]
        if _estimate_messages_size(candidate) > char_budget and selected:
            break
        selected = candidate
        if _estimate_messages_size(selected) > char_budget:
            break
    while selected and getattr(selected[0], "role", None) == "tool":
        selected = selected[1:]
    return selected


def _trim_message_for_context(message: Any) -> Any:
    role = getattr(message, "role", "")
    content_limit = {"system": 20_000, "user": 12_000, "assistant": 4_000, "tool": 4_000}.get(role, 4_000)
    updates: dict[str, Any] = {}
    content = getattr(message, "content", None)
    if isinstance(content, str):
        updates["content"] = _truncate_text(content, content_limit)
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        updates["tool_calls"] = [
            tool_call.model_copy(update={"arguments": _truncate_text(str(tool_call.arguments), 3_000)})
            if hasattr(tool_call, "model_copy")
            else tool_call
            for tool_call in tool_calls
        ]
    if not updates or not hasattr(message, "model_copy"):
        return message
    return message.model_copy(update=updates)


def _build_compaction_summary(omitted_messages: list[Any]) -> str:
    lines = [
        "<context_compaction>",
        "Earlier conversation history was compacted to stay within the model input limit.",
        "Continue the same task. If a required fact, file path, or data value is not present in recent context, verify it again with tools instead of assuming it.",
        f"Omitted messages: {len(omitted_messages)}.",
    ]
    for message in omitted_messages[-12:]:
        role = getattr(message, "role", type(message).__name__)
        if role == "assistant":
            tool_calls = getattr(message, "tool_calls", None) or []
            names = ", ".join(getattr(call, "name", "unknown") for call in tool_calls) or "none"
            lines.append(f"- assistant: {_truncate_text(_content_to_text(getattr(message, 'content', '')), 500)} tool_calls={names}")
        elif role == "tool":
            lines.append(f"- tool {getattr(message, 'name', 'unknown')}: {_truncate_text(_content_to_text(getattr(message, 'content', '')), 500)}")
    lines.append("</context_compaction>")
    return "\n".join(lines)


def _estimate_messages_size(messages: list[Any]) -> int:
    total = 0
    for message in messages:
        total += len(str(getattr(message, "role", ""))) + len(_content_to_text(getattr(message, "content", ""))) + 32
        for tool_call in getattr(message, "tool_calls", None) or []:
            total += len(str(getattr(tool_call, "name", ""))) + len(str(getattr(tool_call, "arguments", ""))) + 64
    return total


def _truncate_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    keep = max(0, limit - 80)
    return text[:keep] + f"\n...[truncated {len(text) - keep} chars for context budget]..."


def _history_to_records(history: Any) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for segment in history or []:
        records.extend(_messages_to_records(segment))
    return records


def _messages_to_records(messages: list[Any], *, turn: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index, message in enumerate(messages, start=1):
        if hasattr(message, "model_dump"):
            record = message.model_dump()
        else:
            record = {"type": type(message).__name__, "content": _content_to_text(getattr(message, "content", ""))}
        record.setdefault("index", index)
        if turn is not None:
            record["turn"] = turn
        records.append(record)
    return records


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif hasattr(item, "model_dump"):
                parts.append(json.dumps(item.model_dump(), ensure_ascii=False))
            else:
                parts.append(repr(item))
        return "\n".join(parts)
    return str(content)


def _sum_token_usage(usages: list[Any]) -> TokenUsageSummary:
    summary = TokenUsageSummary()
    for usage in usages:
        summary.input += int(getattr(usage, "input", 0) or getattr(usage, "prompt_tokens", 0) or 0)
        summary.output += int(getattr(usage, "answer", 0) or getattr(usage, "output", 0) or getattr(usage, "completion_tokens", 0) or 0)
        summary.reasoning += int(getattr(usage, "reasoning", 0) or 0)
    return summary


def _add_message_usage(summary: TokenUsageSummary, assistant_message: Any) -> TokenUsageSummary:
    usage = getattr(assistant_message, "token_usage", None)
    if usage is None:
        return summary
    summary.input += int(getattr(usage, "input", 0) or 0)
    summary.output += int(getattr(usage, "answer", 0) or getattr(usage, "output", 0) or 0)
    summary.reasoning += int(getattr(usage, "reasoning", 0) or 0)
    return summary


def _build_answer_text(*, reason: str, output_files: list[str]) -> str:
    if output_files:
        return f"{reason}\n\nCreated or modified deliverable files:\n" + "\n".join(f"- {path}" for path in output_files)
    return reason


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
