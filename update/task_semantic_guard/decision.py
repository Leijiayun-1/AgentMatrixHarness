from __future__ import annotations

from dataclasses import asdict

from .policies import GuardPolicy
from .schemas import ControlDecision, Finding, FindingArtifact, RepairRequest, SemanticVariable
from .state_store import SemanticStateStore


class DecisionEngine:
    """Turn findings into repair, patch, rollback, or circuit-breaker decisions."""

    def __init__(self, policy: GuardPolicy | None = None) -> None:
        self.policy = policy or GuardPolicy()

    def handle_findings(
        self,
        store: SemanticStateStore,
        artifact: FindingArtifact,
        *,
        turn_index: int,
    ) -> ControlDecision:
        if not artifact.findings:
            if self.policy.phase_boundary_check:
                store.check_phase_boundary(turn_index)
            return ControlDecision(action="none")

        decision = ControlDecision(action="continue", findings=list(artifact.findings))

        for finding in artifact.findings:
            if finding.rule_id in store.unresolvable_rules:
                decision.notes.append(f"Skipped unresolvable rule {finding.rule_id}.")
                continue

            retry_count = store.rule_retry_counter.get(finding.rule_id, 0)
            next_retry_count = retry_count + 1
            store.rule_retry_counter[finding.rule_id] = next_retry_count

            if next_retry_count >= self.policy.max_rule_retries_per_phase:
                self._mark_unresolvable(store, finding)
                decision.action = self._dominant_action(decision.action, "circuit_breaker")
                decision.notes.append(f"Circuit breaker opened for {finding.rule_id}.")
                continue

            strategy = self._resolve_strategy(store, finding)
            if strategy == "auto_patch" and retry_count >= self.policy.auto_patch_escalates_after:
                strategy = "rollback"

            if strategy == "auto_patch" and finding.suggested_fix:
                applied = self._apply_auto_patch(store, finding, turn_index=turn_index)
                decision.applied_patches.extend(applied)
                decision.action = self._dominant_action(decision.action, "auto_patch")
                continue

            if strategy == "rollback":
                repair = self._build_repair_request(finding)
                rollback_turn = finding.rollback_turn if finding.rollback_turn is not None else turn_index
                restored = store.restore_snapshot(rollback_turn)
                if restored:
                    store.record_rollback_event()
                    store.pending_notices.append(
                        f'<state_rollback rule_id="{self._escape_attr(finding.rule_id)}" '
                        f'rollback_turn="{rollback_turn}" reason="{self._escape_attr(finding.why_it_is_wrong)}"/>'
                    )
                else:
                    store.record_rollback_event(failed=True)
                    store.pending_notices.append(
                        f'<state_rollback_failed rule_id="{self._escape_attr(finding.rule_id)}" '
                        f'requested_turn="{rollback_turn}"/>'
                    )
                repair.rollback_turn = rollback_turn
                store.add_repair_request(repair)
                decision.repair_requests.append(repair)
                decision.rollback_turn = rollback_turn
                decision.action = self._dominant_action(decision.action, "rollback")
                continue

            repair = self._build_repair_request(finding)
            if self.policy.mark_affected_variables_stale_on_repair:
                stale_names = store.mark_variables_stale(
                    finding.affected_variables,
                    turn=turn_index,
                    reason=finding.why_it_is_wrong,
                )
                repair.stale_dependents = sorted(set(repair.stale_dependents + stale_names))
            store.add_repair_request(repair)
            decision.repair_requests.append(repair)
            decision.action = self._dominant_action(decision.action, "targeted_repair")

        if self.policy.phase_boundary_check:
            store.check_phase_boundary(turn_index)
        return decision

    def handle_disputes(
        self,
        store: SemanticStateStore,
        disputes: list[dict[str, str]],
        *,
        turn_index: int,
    ) -> ControlDecision:
        decision = ControlDecision(action="none")
        for dispute in disputes:
            rule_id = dispute.get("rule_id", "")
            correction_turn = store.pending_auto_corrections.get(rule_id)
            if correction_turn is None:
                continue
            if store.restore_snapshot(correction_turn):
                store.record_rollback_event()
                store.pending_notices.append(
                    f'<state_rollback rule_id="{self._escape_attr(rule_id)}" '
                    f'rollback_turn="{correction_turn}" reason="{self._escape_attr(dispute.get("reason", ""))}"/>'
                )
                decision.action = self._dominant_action(decision.action, "rollback")
                decision.rollback_turn = correction_turn
            store.pending_auto_corrections.pop(rule_id, None)
            store.rule_retry_counter[rule_id] = store.rule_retry_counter.get(rule_id, 0) + 1
        if self.policy.phase_boundary_check:
            store.check_phase_boundary(turn_index)
        return decision

    def _apply_auto_patch(
        self,
        store: SemanticStateStore,
        finding: Finding,
        *,
        turn_index: int,
    ) -> list[SemanticVariable]:
        store.apply_updates(
            [asdict(item) for item in finding.suggested_fix],
            written_turn=turn_index,
            confidence="overridden_by_enforcer",
        )
        store.pending_auto_corrections[finding.rule_id] = turn_index
        repair = self._build_repair_request(finding)
        store.pending_notices.append(
            f'<auto_correction rule_id="{self._escape_attr(finding.rule_id)}" '
            f'reason="{self._escape_attr(finding.why_it_is_wrong)}"/>'
        )
        store.add_repair_request(repair)
        return list(finding.suggested_fix)

    def _build_repair_request(self, finding: Finding) -> RepairRequest:
        return RepairRequest(
            repair_id=f"repair_{finding.finding_id}",
            rule_id=finding.rule_id,
            severity=finding.severity,
            problem_type=finding.problem_type,
            expected=finding.expected,
            actual=finding.actual,
            diagnosis=finding.why_it_is_wrong,
            repair_instruction=finding.repair_instruction,
            evidence_refs=list(finding.evidence_refs),
            affected_variables=list(finding.affected_variables),
            stale_dependents=list(finding.stale_dependents),
            rollback_turn=finding.rollback_turn,
            dispute_allowed=finding.dispute_allowed,
        )

    def _resolve_strategy(self, store: SemanticStateStore, finding: Finding) -> str:
        if finding.resolution_strategy != "follow_rule":
            return finding.resolution_strategy
        for rule in store.active_rules:
            if rule.rule_id == finding.rule_id:
                return rule.resolution_strategy
        return self.policy.default_resolution_strategy

    def _mark_unresolvable(self, store: SemanticStateStore, finding: Finding) -> None:
        store.unresolvable_rules.add(finding.rule_id)
        store.record_circuit_breaker_event()
        for variable_name in finding.affected_variables:
            entry = store.state_dict.get(variable_name)
            if entry is not None:
                entry.status = "unresolvable"
        store.pending_notices.append(
            f'<circuit_breaker rule_id="{self._escape_attr(finding.rule_id)}" status="unresolvable" '
            f'reason="{self._escape_attr(finding.why_it_is_wrong)}"/>'
        )

    def _dominant_action(self, current: str, candidate: str) -> str:
        rank = {
            "none": 0,
            "continue": 0,
            "auto_patch": 1,
            "targeted_repair": 2,
            "rollback": 3,
            "circuit_breaker": 4,
        }
        return candidate if rank.get(candidate, 0) >= rank.get(current, 0) else current

    def _escape_attr(self, value: str) -> str:
        return str(value).replace('"', "'")
