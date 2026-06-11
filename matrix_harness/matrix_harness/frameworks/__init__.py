from __future__ import annotations

from .langgraph import LangGraphAdapter
from .openai_agents import OpenAIAgentsAdapter
from .stirrup import StirrupAdapter


def get_framework_adapter(name: str):
    normalized = name.strip().lower().replace("-", "_")
    if normalized == "stirrup":
        return StirrupAdapter()
    if normalized == "langgraph":
        return LangGraphAdapter()
    if normalized in {"openai_agents", "openai_agent", "agents"}:
        return OpenAIAgentsAdapter()
    raise ValueError(f"Unknown framework adapter: {name}")


__all__ = ["LangGraphAdapter", "OpenAIAgentsAdapter", "StirrupAdapter", "get_framework_adapter"]
