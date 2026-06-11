from __future__ import annotations

from pathlib import Path


def read_ids_file(path: str | Path | None) -> list[str] | None:
    if path is None:
        return None
    ids: list[str] = []
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        ids.append(line)
    return ids


def collect_output_files(task_output_dir: Path) -> list[str]:
    excluded_dirs = {"reference", "deliverables", "input", "_workspace"}
    excluded_files = {
        "trajectory.jsonl",
        "semantic_state.json",
        "semantic_state.failed.json",
        "guard_metadata.json",
        "framework_metadata.json",
        "workspace_metadata.json",
        "result.json",
        "grade.json",
    }
    files: list[str] = []
    if not task_output_dir.exists():
        return files
    for path in sorted(task_output_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(task_output_dir)
        if rel.name in excluded_files:
            continue
        if rel.parts and rel.parts[0] in excluded_dirs:
            continue
        files.append(str(rel))
    return files
