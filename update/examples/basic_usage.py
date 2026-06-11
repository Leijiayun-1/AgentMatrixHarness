from __future__ import annotations

import asyncio

from task_semantic_guard import (
    GuardPolicy,
    SemanticGuardSession,
    TaskSpec,
    ToolResultEvent,
    TurnObservation,
)


async def main() -> None:
    session = await SemanticGuardSession.create(
        TaskSpec(
            description="Compare two supplier quotes and create a cost report.",
            uploaded_files=["quotes.xlsx"],
            max_turns=8,
        ),
        policy=GuardPolicy(extractor_frequency="never", auditor_frequency="never"),
    )

    first_patch = session.before_turn(1)
    print("=== TURN 1 PATCH ===")
    print(first_patch.text)

    await session.after_turn(
        TurnObservation(
            turn_index=1,
            assistant_text=(
                "I inspected the quote and found supplier A's unit price.\n"
                "<state_update>"
                '<variable name="supplier_a_unit_price" value="INR 285" '
                'category="data_fact" source="quotes.xlsx:Sheet1"/>'
                "</state_update>"
            ),
            tool_results=[
                ToolResultEvent(
                    tool_name="code_exec",
                    content="Read quotes.xlsx successfully. Supplier A unit price = INR 285.",
                    success=True,
                )
            ],
        )
    )

    second_patch = session.before_turn(2)
    print("\n=== TURN 2 PATCH ===")
    print(second_patch.text)


if __name__ == "__main__":
    asyncio.run(main())
