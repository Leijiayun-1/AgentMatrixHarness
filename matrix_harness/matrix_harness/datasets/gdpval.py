from __future__ import annotations

import json
import logging
import re
import shutil
from pathlib import Path
from typing import Any

from matrix_harness.core.contracts import DatasetLoadConfig, RunResult, TaskPackage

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
        return None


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
    rubric = str(row.get("rubric_pretty") or "").strip()
    rubric_section = f"\n\nScoring rubric for awareness:\n{rubric}" if rubric else ""
    return (
        f"GDPVal task id: {row.get('task_id', '')}\n"
        f"Sector: {row.get('sector', '')}\n"
        f"Occupation: {row.get('occupation', '')}\n\n"
        f"{row.get('prompt', '')}\n\n"
        "Available input attachments:\n"
        f"{reference_lines}"
        f"{rubric_section}\n\n"
        "Completion requirements:\n"
        "- Save the requested deliverable as a file in the execution workspace.\n"
        "- Use the exact basename requested by the task or rubric when one is specified.\n"
        "- After the final deliverable exists, stop self-checking and call the finish tool with every created or modified deliverable file.\n"
        "- Do not finish with scratch scripts, temporary analysis files, or input reference files."
    )


def _expected_stems(row: dict[str, Any]) -> set[str]:
    text = "\n".join(str(row.get(key, "")) for key in ("prompt", "rubric_pretty", "rubric_json"))
    stems: set[str] = set()
    for pattern in [
        r"basename is ['\"]([^'\"]+)['\"]",
        r"spreadsheet titled [‘'“\"]([^’'”\"]+)[’'”\"]",
        r"workbook (?:file )?(?:named|titled) [‘'“\"]([^’'”\"]+)[’'”\"]",
    ]:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            candidate = match.group(1).strip()
            if candidate:
                stems.add(Path(candidate).stem.lower())
    for rel_path in row.get("deliverable_files") or []:
        if isinstance(rel_path, str):
            stems.add(Path(rel_path).stem.lower())
    return stems
