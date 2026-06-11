from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


ExtractorFrequency = Literal["never", "every_turn", "every_3_turns", "only_when_agent_silent"]
AuditorFrequency = Literal["never", "every_turn", "every_3_turns", "on_state_change"]
InjectionMode = Literal["delta", "checkpoint_every_turn"]


@dataclass
class GuardPolicy:
    extractor_frequency: ExtractorFrequency = "every_turn"
    auditor_frequency: AuditorFrequency = "every_turn"
    injection_mode: InjectionMode = "delta"
    checkpoint_every_n_turns: int | None = None
    max_rule_retries_per_phase: int = 3
    default_resolution_strategy: str = "targeted_repair"
    mark_affected_variables_stale_on_repair: bool = True
    auto_patch_escalates_after: int = 1
    phase_boundary_check: bool = True
