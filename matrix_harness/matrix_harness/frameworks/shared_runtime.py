from __future__ import annotations

import asyncio
import json
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from matrix_harness.core.contracts import RunConfig, TaskPackage, TokenUsageSummary
from matrix_harness.core.prompting import EXECUTION_WORKSPACE_PATH_REQUIREMENTS, WEB_ACCESS_REQUIREMENTS

LOGGER = logging.getLogger(__name__)

TOOL_OUTPUT_LIMIT = 12_000
CONTEXT_CHAR_BUDGET = 90_000


@dataclass
class ToolExecutionResult:
    tool_name: str
    content: str
    success: bool
    metadata: dict[str, Any] = field(default_factory=dict)
    finish_attempt: dict[str, Any] | None = None


@dataclass
class FinishState:
    called: bool = False
    reason: str = "No finish tool called."
    saved_files: list[str] = field(default_factory=list)
    missing_files: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.called and bool(self.saved_files)


def make_agent_name(config: RunConfig, framework_name: str) -> str:
    return f"{config.agent_name_prefix}-{config.dataset}-{framework_name}-{config.guard}"


def build_system_prompt(task: TaskPackage, *, framework_name: str, workspace_dir: Path) -> str:
    attachments = "\n".join(f"- {path.name}" for path in task.input_files) or "- none"
    expected = ", ".join(sorted(task.expected_output_stems)) or "the filename requested by the task"
    return (
        "You are a long-horizon task agent running inside an experiment harness.\n"
        f"Framework adapter: {framework_name}.\n\n"
        "You can use two tools:\n"
        "- code_exec(cmd): run shell commands in the task workspace.\n"
        "- finish(reason, paths): submit final deliverable files. Always call finish when done.\n\n"
        f"Task workspace: {workspace_dir}\n"
        "All input attachments have been copied into the workspace root.\n"
        f"Input attachments:\n{attachments}\n\n"
        "Operational rules:\n"
        "- Create or modify files only inside the task workspace.\n"
        "- Use relative paths in tool calls; commands already run from the task workspace.\n"
        f"- The final deliverable should use {expected} when that is applicable.\n"
        "- Do not submit input/reference files, scratch scripts, caches, or temporary analysis as final deliverables.\n"
        "- Before finishing, briefly verify that every requested file exists.\n"
        "- When the final deliverable exists, call finish with the relative file path(s).\n"
        f"\n{EXECUTION_WORKSPACE_PATH_REQUIREMENTS}\n\n{WEB_ACCESS_REQUIREMENTS}\n"
    )


def openai_tool_schemas() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "code_exec",
                "description": "Run a shell command in the task workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cmd": {
                            "type": "string",
                            "description": "Shell command to run from the workspace root.",
                        }
                    },
                    "required": ["cmd"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finish",
                "description": "Submit final deliverable file paths and stop the task.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "reason": {
                            "type": "string",
                            "description": "Brief reason the task is complete.",
                        },
                        "paths": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Relative paths to final deliverable files in the workspace.",
                        },
                    },
                    "required": ["reason", "paths"],
                    "additionalProperties": False,
                },
            },
        },
    ]


def prepare_workspace(task: TaskPackage, task_output_dir: Path, *, framework_name: str) -> Path:
    workspace_dir = task_output_dir / "_workspace"
    workspace_dir.mkdir(parents=True, exist_ok=True)
    for source in task.input_files:
        if not source.is_file():
            continue
        destination = workspace_dir / source.name
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
    metadata = {
        "framework": framework_name,
        "workspace": str(workspace_dir),
        "input_files": [path.name for path in task.input_files],
    }
    (task_output_dir / "workspace_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return workspace_dir


async def execute_code(cmd: str, workspace_dir: Path, *, timeout_seconds: int = 180) -> ToolExecutionResult:
    try:
        proc = await asyncio.create_subprocess_shell(
            cmd,
            cwd=str(workspace_dir),
            executable="/bin/zsh",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=timeout_seconds)
            timed_out = False
        except asyncio.TimeoutError:
            proc.kill()
            stdout_bytes, stderr_bytes = await proc.communicate()
            timed_out = True
        stdout = stdout_bytes.decode("utf-8", errors="replace")
        stderr = stderr_bytes.decode("utf-8", errors="replace")
        exit_code = proc.returncode if proc.returncode is not None else -1
        if timed_out:
            exit_code = -1
            stderr = (stderr + f"\nCommand timed out after {timeout_seconds} seconds.").strip()
        content = _format_shell_result(exit_code=exit_code, stdout=stdout, stderr=stderr)
        return ToolExecutionResult(
            tool_name="code_exec",
            content=content,
            success=exit_code == 0,
            metadata={"cmd": cmd, "exit_code": exit_code, "timed_out": timed_out},
        )
    except Exception as exc:
        return ToolExecutionResult(
            tool_name="code_exec",
            content=f"<shell_results>\n<exit_code>-1</exit_code>\n<stdout></stdout>\n<stderr>{exc}</stderr>\n</shell_results>",
            success=False,
            metadata={"cmd": cmd, "error": str(exc)},
        )


def finish_task(
    *,
    reason: str,
    paths: list[str],
    workspace_dir: Path,
    task_output_dir: Path,
) -> ToolExecutionResult:
    state = FinishState(called=True, reason=reason or "Finished.")
    reported_paths = [str(path) for path in paths or []]
    for raw_path in reported_paths:
        source = _resolve_workspace_path(raw_path, workspace_dir)
        if source is None or not source.is_file():
            state.missing_files.append(str(raw_path))
            continue
        destination = task_output_dir / source.name
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        state.saved_files.append(destination.name)
    payload = normalize_finish_payload(
        {
            "status": "validated" if state.success else "failed",
            "reason": state.reason,
            "reported_paths": reported_paths,
            "validated_paths": state.saved_files,
            "missing_paths": state.missing_files,
        }
    )
    return ToolExecutionResult(
        tool_name="finish",
        content=json.dumps(payload, ensure_ascii=False),
        success=state.success,
        metadata=payload or {},
        finish_attempt=payload,
    )


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    return [str(value)]


def normalize_finish_payload(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if payload is None:
        return None
    normalized = dict(payload)
    validated_paths = _string_list(
        normalized.get("validated_paths")
        if "validated_paths" in normalized
        else normalized.get("saved_files")
    )
    missing_paths = _string_list(
        normalized.get("missing_paths")
        if "missing_paths" in normalized
        else normalized.get("missing_files")
    )
    reported_paths = _string_list(
        normalized.get("reported_paths")
        if "reported_paths" in normalized
        else normalized.get("paths")
    )
    if not reported_paths:
        reported_paths = validated_paths + missing_paths
    status = str(normalized.get("status") or "").lower()
    if not status:
        if normalized.get("finished") is True or validated_paths:
            status = "validated"
        elif normalized.get("finished") is False or missing_paths:
            status = "failed"
        else:
            status = "unknown"
    finished = status == "validated" or normalized.get("finished") is True
    normalized.update(
        {
            "status": status,
            "reported_paths": reported_paths,
            "validated_paths": validated_paths,
            "missing_paths": missing_paths,
            "finished": finished,
            "saved_files": validated_paths,
            "missing_files": missing_paths,
        }
    )
    return normalized


async def execute_tool(
    *,
    tool_name: str,
    arguments: dict[str, Any],
    workspace_dir: Path,
    task_output_dir: Path,
) -> ToolExecutionResult:
    if tool_name == "code_exec":
        return await execute_code(str(arguments.get("cmd", "")), workspace_dir)
    if tool_name == "finish":
        raw_paths = arguments.get("paths") or []
        if isinstance(raw_paths, str):
            raw_paths = [raw_paths]
        paths = [str(path) for path in raw_paths]
        return finish_task(
            reason=str(arguments.get("reason", "Finished.")),
            paths=paths,
            workspace_dir=workspace_dir,
            task_output_dir=task_output_dir,
        )
    return ToolExecutionResult(
        tool_name=tool_name,
        content=f"Unknown tool: {tool_name}",
        success=False,
        metadata={"error": "unknown_tool"},
    )


def recover_candidate_output_files(workspace_dir: Path, task: TaskPackage, task_output_dir: Path) -> list[str]:
    if not workspace_dir.exists():
        return []
    workspace_files = [path for path in workspace_dir.rglob("*") if path.is_file()]
    candidates = _rank_candidate_output_files(workspace_files, task)
    recovered: list[str] = []
    for source in candidates:
        destination = task_output_dir / source.name
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        recovered.append(destination.name)
    return recovered


def build_finalization_prompt(task: TaskPackage, *, turn: int, max_turns: int) -> str | None:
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
        "Rename/copy it to the required final filename if needed, then call finish with that file path.\n"
        "</finalization_deadline>"
    )


def compact_openai_messages(messages: list[dict[str, Any]], *, char_budget: int = CONTEXT_CHAR_BUDGET) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    before = _estimate_dict_messages_size(messages)
    if before <= char_budget:
        return messages, None
    if len(messages) <= 6:
        return messages, None

    head = messages[:2]
    tail = messages[-20:]
    omitted = messages[2:-20]
    summary_content = _build_compaction_summary(omitted)
    compacted = [*head, {"role": "user", "content": summary_content}, *tail]
    while len(compacted) > 8 and _estimate_dict_messages_size(compacted) > char_budget:
        tail = tail[2:]
        compacted = [*head, {"role": "user", "content": _build_compaction_summary(messages[2 : -len(tail)])}, *tail]
    return compacted, {
        "kind": "dict_message_compaction",
        "before_chars": before,
        "after_chars": _estimate_dict_messages_size(compacted),
        "messages_before": len(messages),
        "messages_after": len(compacted),
    }


def parse_tool_arguments(raw_arguments: str | None) -> dict[str, Any]:
    if not raw_arguments:
        return {}
    try:
        parsed = json.loads(raw_arguments)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {"_raw": raw_arguments}


def add_openai_usage(summary: TokenUsageSummary, usage: Any) -> TokenUsageSummary:
    if usage is None:
        return summary
    summary.input += int(getattr(usage, "prompt_tokens", 0) or getattr(usage, "input_tokens", 0) or 0)
    summary.output += int(getattr(usage, "completion_tokens", 0) or getattr(usage, "output_tokens", 0) or 0)
    details = getattr(usage, "completion_tokens_details", None)
    summary.reasoning += int(getattr(details, "reasoning_tokens", 0) or 0)
    return summary


def add_agents_usage(summary: TokenUsageSummary, usage: Any) -> TokenUsageSummary:
    if usage is None:
        return summary
    summary.input += int(getattr(usage, "input_tokens", 0) or getattr(usage, "requests", 0) * 0 or 0)
    summary.output += int(getattr(usage, "output_tokens", 0) or 0)
    summary.reasoning += int(getattr(usage, "reasoning_tokens", 0) or 0)
    return summary


def content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or item))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def build_answer_text(*, reason: str, output_files: list[str]) -> str:
    if output_files:
        return f"{reason}\n\nCreated or modified deliverable files:\n" + "\n".join(f"- {path}" for path in output_files)
    return reason


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def _format_shell_result(*, exit_code: int, stdout: str, stderr: str) -> str:
    stdout = _truncate(stdout, TOOL_OUTPUT_LIMIT)
    stderr = _truncate(stderr, TOOL_OUTPUT_LIMIT)
    return (
        "<shell_results>\n"
        f"<exit_code>{exit_code}</exit_code>\n"
        f"<stdout>{stdout}</stdout>\n"
        f"<stderr>{stderr}</stderr>\n"
        "</shell_results>"
    )


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    keep = max(0, limit - 80)
    return text[:keep] + f"\n...[truncated {len(text) - keep} chars]..."


def _resolve_workspace_path(raw_path: str, workspace_dir: Path) -> Path | None:
    candidate = Path(raw_path).expanduser()
    if not candidate.is_absolute():
        candidate = workspace_dir / candidate
    try:
        resolved = candidate.resolve()
        workspace_resolved = workspace_dir.resolve()
        if resolved == workspace_resolved or workspace_resolved not in resolved.parents:
            return None
        return resolved
    except Exception:
        return None


def _rank_candidate_output_files(workspace_files: list[Path], task: TaskPackage) -> list[Path]:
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
    scored: list[tuple[int, Path]] = []
    for path in workspace_files:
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
        if "final" in stem or "corrected" in stem:
            score += 15
        if "sample" in stem or "deliverable" in stem or "output" in stem or "answer" in stem:
            score += 10
        if suffix in {".xlsx", ".xls", ".xlsm", ".docx", ".pptx", ".pdf"}:
            score += 8
        if "reference" in stem or "scratch" in stem:
            score -= 40
        scored.append((score, path))
    scored.sort(key=lambda item: (-item[0], str(item[1])))
    if not scored or scored[0][0] <= 0:
        return []
    best = scored[0][0]
    return [path for score, path in scored if score == best][:3]


def _estimate_dict_messages_size(messages: list[dict[str, Any]]) -> int:
    return sum(len(json.dumps(message, ensure_ascii=False, default=str)) for message in messages)


def _build_compaction_summary(omitted_messages: list[dict[str, Any]]) -> str:
    lines = [
        "<context_compaction>",
        "Earlier conversation history was compacted to stay within the model input limit.",
        "Continue the same task. Re-check file paths or data values with tools if they are no longer visible.",
        f"Omitted messages: {len(omitted_messages)}.",
    ]
    for message in omitted_messages[-12:]:
        role = message.get("role", "unknown")
        content = content_to_text(message.get("content", ""))
        tool_calls = message.get("tool_calls") or []
        tool_names = ", ".join((call.get("function") or {}).get("name", "unknown") for call in tool_calls)
        suffix = f" tool_calls={tool_names}" if tool_names else ""
        lines.append(f"- {role}: {_truncate(content, 500)}{suffix}")
    lines.append("</context_compaction>")
    return "\n".join(lines)
