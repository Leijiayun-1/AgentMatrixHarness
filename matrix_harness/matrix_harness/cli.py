from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path

from .core.files import read_ids_file
from .core.runner import run_combo, run_sweep
from .env import load_env_file


DEFAULT_AGENTIF_DIR = Path("/Users/sgyk/Desktop/AgentHarness/AgentIF-OneDay")
DEFAULT_GDPVAL_DIR = Path("/Users/sgyk/Desktop/AgentHarness/gdpval")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run dataset/framework/guard matrix experiments.")
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="Run one dataset/framework/guard combination.")
    _add_common_args(run_parser)
    run_parser.add_argument("--dataset", choices=["agentifoneday", "gdpval"], required=True)
    run_parser.add_argument("--framework", choices=["stirrup", "langgraph", "openai_agents"], required=True)
    run_parser.add_argument("--guard", choices=["off", "semantic"], required=True)
    run_parser.add_argument("--dataset-dir", default=None)

    sweep_parser = subparsers.add_parser("sweep", help="Run multiple combinations.")
    _add_common_args(sweep_parser)
    sweep_parser.add_argument("--datasets", default="agentifoneday,gdpval")
    sweep_parser.add_argument("--frameworks", default="stirrup")
    sweep_parser.add_argument("--guards", default="off,semantic")
    sweep_parser.add_argument("--agentifoneday-dir", default=str(DEFAULT_AGENTIF_DIR))
    sweep_parser.add_argument("--gdpval-dir", default=str(DEFAULT_GDPVAL_DIR))

    return parser


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--split", default="train")
    parser.add_argument("--task-ids", nargs="*", default=None)
    parser.add_argument("--task-ids-file", default=None)
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--output-dir", default="matrix_outputs")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--docker-image", default="python:3.12-slim")
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--agent-name-prefix", default="Matrix")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])


async def _main_async(args: argparse.Namespace) -> None:
    task_ids = read_ids_file(args.task_ids_file)
    if args.task_ids:
        task_ids = (task_ids or []) + args.task_ids

    output_root = Path(args.output_dir).expanduser().resolve()
    common = dict(
        output_root=output_root,
        split=args.split,
        task_ids=task_ids,
        max_tasks=args.max_tasks,
        model=args.model,
        api_key=args.api_key or os.environ.get("OPENAI_API_KEY"),
        base_url=args.base_url or os.environ.get("OPENAI_BASE_URL"),
        use_local=args.local,
        docker_image=args.docker_image,
        max_turns=args.max_turns,
        max_output_tokens=args.max_output_tokens,
        agent_name_prefix=args.agent_name_prefix,
    )

    if args.command == "run":
        await run_combo(
            dataset=args.dataset,
            framework=args.framework,
            guard=args.guard,
            dataset_dir=_dataset_dir_for_run(args.dataset, args.dataset_dir),
            **common,
        )
        return

    if args.command == "sweep":
        await run_sweep(
            datasets=_split_csv(args.datasets),
            frameworks=_split_csv(args.frameworks),
            guards=_split_csv(args.guards),
            dataset_dirs={
                "agentifoneday": Path(args.agentifoneday_dir).expanduser().resolve(),
                "gdpval": Path(args.gdpval_dir).expanduser().resolve(),
            },
            **common,
        )
        return

    raise ValueError("Choose a subcommand: run or sweep.")


def _dataset_dir_for_run(dataset: str, value: str | None) -> Path:
    if value:
        return Path(value).expanduser().resolve()
    if dataset == "agentifoneday":
        return DEFAULT_AGENTIF_DIR
    if dataset == "gdpval":
        return DEFAULT_GDPVAL_DIR
    raise ValueError(f"No default dataset dir for {dataset}")


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> None:
    load_env_file()
    parser = build_parser()
    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    asyncio.run(_main_async(args))
