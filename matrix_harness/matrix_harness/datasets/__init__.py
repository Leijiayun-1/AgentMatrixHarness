from __future__ import annotations

from .agentifoneday import AgentIFOneDayAdapter
from .gdpval import GDPValAdapter


def get_dataset_adapter(name: str):
    normalized = name.strip().lower().replace("-", "").replace("_", "")
    if normalized in {"agentifoneday", "agentif"}:
        return AgentIFOneDayAdapter()
    if normalized == "gdpval":
        return GDPValAdapter()
    raise ValueError(f"Unknown dataset adapter: {name}")


__all__ = ["AgentIFOneDayAdapter", "GDPValAdapter", "get_dataset_adapter"]
