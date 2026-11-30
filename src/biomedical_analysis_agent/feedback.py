"""Bounded deterministic execution feedback."""

from __future__ import annotations

from typing import Any


def evaluate_execution(metrics: dict[str, Any], trace: list[dict[str, Any]], *, revision_index: int = 0, max_revisions: int = 1) -> dict[str, Any]:
    failed = [item for item in trace if item.get("status") in {"failed", "skipped"}]
    if failed and revision_index < max_revisions:
        return {"action": "revise", "reason": "One or more executed steps failed or were skipped.", "failed_steps": [item.get("step_id") for item in failed], "revision_index": revision_index}
    return {"action": "stop", "reason": "Execution completed within the bounded feedback budget.", "failed_steps": [item.get("step_id") for item in failed], "revision_index": revision_index}
