from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path

from task_semantic_guard import (
    Finding,
    FindingArtifact,
    GuardPolicy,
    PlanArtifact,
    PlannedPhase,
    RuleSpec,
    SemanticGuardSession,
    SemanticStateStore,
    TaskSpec,
    TurnObservation,
    load_store,
    save_store,
)


class StaticAuditor:
    def __init__(self, artifact: FindingArtifact) -> None:
        self.artifact = artifact

    async def audit(self, observation: TurnObservation, store: SemanticStateStore) -> FindingArtifact:
        return self.artifact


def _plan() -> PlanArtifact:
    return PlanArtifact(
        task_understanding="Create a report.",
        phases=[
            PlannedPhase(
                name="execution",
                goal="Extract data and create output.",
                turn_budget=4,
                variables_to_extract=["unit_price", "total_cost", "final_deliverable_path"],
            )
        ],
        total_turn_budget=4,
        key_rules=[
            RuleSpec(
                rule_id="rule_currency",
                category="explicit_instruction",
                text="Use INR for final cost.",
                resolution_strategy="targeted_repair",
            )
        ],
    )


class SemanticGuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_overwrite_tracks_history_and_marks_dependents_stale(self) -> None:
        store = SemanticStateStore(_plan())
        store.apply_updates(
            [
                {
                    "name": "unit_price",
                    "value": "10",
                    "category": "data_fact",
                    "source": "quote.pdf",
                },
                {
                    "name": "total_cost",
                    "value": "1000",
                    "category": "intermediate_result",
                    "source": "agent",
                    "derived_from": ["unit_price"],
                },
            ],
            written_turn=1,
            confidence="agent",
        )

        store.apply_updates(
            [
                {
                    "name": "unit_price",
                    "value": "12",
                    "category": "data_fact",
                    "source": "quote.pdf",
                    "update_mode": "overwrite",
                    "reason": "Corrected table row.",
                }
            ],
            written_turn=2,
            confidence="agent",
        )

        self.assertEqual(store.state_dict["unit_price"].value_history, ["10"])
        self.assertEqual(store.state_dict["unit_price"].value, "12")
        self.assertTrue(store.state_dict["total_cost"].stale)

    async def test_delta_prompt_does_not_repeat_current_state_or_rules(self) -> None:
        session = SemanticGuardSession.from_plan(
            task=TaskSpec(description="Create a report.", max_turns=4),
            plan=_plan(),
            policy=GuardPolicy(extractor_frequency="never", auditor_frequency="never"),
        )

        first_patch = session.before_turn(1)
        self.assertIn("<semantic_checkpoint", first_patch.text)
        self.assertIn("<active_rules>", first_patch.text)
        self.assertIn("<current_state>", first_patch.text)

        await session.after_turn(
            TurnObservation(
                turn_index=1,
                assistant_text=(
                    "I found the price.\n"
                    "<state_update>"
                    '<variable name="unit_price" value="INR 10" category="data_fact" source="quote.pdf"/>'
                    "</state_update>"
                ),
            )
        )
        second_patch = session.before_turn(2)

        self.assertIn("<semantic_delta", second_patch.text)
        self.assertIn("unit_price", second_patch.text)
        self.assertNotIn("<active_rules>", second_patch.text)
        self.assertNotIn("<current_state>", second_patch.text)

    async def test_repair_request_contains_actionable_diagnosis(self) -> None:
        finding = Finding(
            finding_id="f1",
            rule_id="rule_currency",
            severity="hard",
            problem_type="invalid_calculation",
            expected="Final cost must be calculated in INR.",
            actual="total_cost was calculated in USD.",
            why_it_is_wrong="The task requires INR but total_cost used a USD unit price without conversion.",
            repair_instruction="Recompute total_cost using the INR price or an explicit exchange-rate conversion.",
            affected_variables=["total_cost"],
            evidence_refs=["turn_1.evidence_1"],
            resolution_strategy="targeted_repair",
        )
        session = SemanticGuardSession.from_plan(
            task=TaskSpec(description="Create a report.", max_turns=4),
            plan=_plan(),
            auditor=StaticAuditor(FindingArtifact(findings=[finding])),
            policy=GuardPolicy(extractor_frequency="never", auditor_frequency="every_turn"),
        )
        session.before_turn(1)
        await session.after_turn(
            TurnObservation(
                turn_index=1,
                assistant_text=(
                    "<state_update>"
                    '<variable name="total_cost" value="USD 1000" category="intermediate_result" source="agent"/>'
                    "</state_update>"
                ),
            )
        )

        patch = session.before_turn(2)
        self.assertIn("<repair_requests>", patch.text)
        self.assertIn("Final cost must be calculated in INR.", patch.text)
        self.assertIn("total_cost used a USD unit price", patch.text)
        self.assertIn("Recompute total_cost", patch.text)
        self.assertTrue(session.store.state_dict["total_cost"].stale)

    async def test_path_planned_variable_requires_finish_validation(self) -> None:
        store = SemanticStateStore(_plan())
        store.apply_updates(
            [
                {
                    "name": "saved_report_path",
                    "value": "final_report.xlsx",
                    "category": "intermediate_result",
                    "source": "agent",
                }
            ],
            written_turn=1,
            confidence="agent",
        )

        progress = store.planned_variables["execution"]["final_deliverable_path"]
        self.assertEqual(progress.status, "candidate")
        self.assertIn("not been runtime-verified", progress.reason or "")

        store.record_runtime_env_state(
            "env.generated_files",
            {"paths": ["final_report.xlsx"], "count": 1, "truncated": False},
            written_turn=1,
        )
        self.assertEqual(progress.status, "candidate")
        self.assertIn("finish has not validated", progress.reason or "")

        store.record_runtime_env_state(
            "env.finish.validated_paths",
            ["final_report.xlsx"],
            written_turn=2,
            source="finish_tool",
        )
        self.assertEqual(progress.status, "satisfied")

    async def test_store_persistence_roundtrip(self) -> None:
        store = SemanticStateStore(_plan())
        store.apply_updates(
            [
                {
                    "name": "unit_price",
                    "value": "INR 10",
                    "category": "data_fact",
                    "source": "quote.pdf",
                }
            ],
            written_turn=1,
            confidence="agent",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "state.json"
            save_store(store, path)
            restored = load_store(path)

        self.assertEqual(restored.version, store.version)
        self.assertEqual(restored.state_dict["unit_price"].value, "INR 10")
        self.assertEqual(restored.plan.task_understanding, "Create a report.")


if __name__ == "__main__":
    unittest.main()
