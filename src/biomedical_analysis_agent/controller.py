"""Bounded autonomous execute-diagnose-revise controller."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from .contracts import AnalysisAttempt, AnalysisPlan, ChallengeAssessment, DatasetProfile, DiagnosticResult, FeedbackAction, FeedbackDecision, ResourceConstraints, jsonable
from .diagnostics import clustering_diagnostics, matched_vs_shuffled_diagnostics, quality_diagnostics
from .execution import execute_plan
from .validation import validate_plan


def _plan_signature(plan: AnalysisPlan) -> str:
    return json.dumps(plan.to_dict(), sort_keys=True, default=str)


def _diagnose(plan: AnalysisPlan, execution: dict[str, Any], *, seed: int) -> tuple[DiagnosticResult, ...]:
    metrics = execution["metrics"]
    context = execution["context"]
    diagnostics: list[DiagnosticResult] = []
    if plan.scientific_objective.normalized == "exploratory_clustering":
        labels_artifact = context.artifacts.get("cluster_assignments")
        embedding_artifact = context.artifacts.get("reduced_embedding")
        if labels_artifact and embedding_artifact:
            labels = labels_artifact.value.get("labels") if isinstance(labels_artifact.value, dict) else labels_artifact.value
            embedding = embedding_artifact.value.get("embedding") if isinstance(embedding_artifact.value, dict) else embedding_artifact.value
            diagnostics.append(clustering_diagnostics(embedding, labels, seed=seed, n_clusters=len(set(labels))))
    elif plan.scientific_objective.normalized == "cross_modal_association":
        if "matched_mean_similarity" in metrics:
            diagnostics.append(matched_vs_shuffled_diagnostics(metrics.get("matched_mean_similarity"), metrics.get("shuffled_mean_similarity"), n_pairs=int(metrics.get("matched_pairs", 0)), seed=seed))
        elif "paired_cosine_mean" in metrics:
            observed = float(metrics["paired_cosine_mean"])
            shuffled = float(metrics.get("shuffled_cosine_mean", 0.0))
            diagnostics.append(DiagnosticResult("multiome_concordance", "cross_modal_association", "ok", {"paired_cosine_mean": observed, "shuffled_cosine_mean": shuffled, "effect_size": observed - shuffled, "n_pairs": int(metrics.get("n_pairs", 0))}, ("Observed paired and shuffled statistics use the same pair count.",), {}, ("Small pair counts limit inferential strength.",)))
    elif plan.scientific_objective.normalized == "quality_assessment":
        image = context.artifacts.get("image_quality_summary"); text = context.artifacts.get("text_summary")
        if image and text:
            image_value = image.value; text_value = text.value
            diagnostics.append(quality_diagnostics(record_count=int(image_value.get("record_count", 0)), valid_image_count=int(image_value.get("valid_image_count", 0)), caption_lengths=list(text_value.get("lengths", [])), captions=list(text_value.get("captions", []))))
            if "matched_mean_similarity" in metrics:
                diagnostics.append(matched_vs_shuffled_diagnostics(metrics.get("matched_mean_similarity"), metrics.get("shuffled_mean_similarity"), n_pairs=int(metrics.get("matched_pairs", 0)), seed=seed))
    return tuple(diagnostics)


def _decision(plan: AnalysisPlan, diagnostics: tuple[DiagnosticResult, ...], *, revision_index: int, max_revisions: int) -> FeedbackDecision:
    if not diagnostics:
        return FeedbackDecision(FeedbackAction.STOP, "no_diagnostic", ("No objective-specific diagnostic was available.",), "A result without a diagnostic cannot be judged adequate.", "No change", "Avoid unsupported scientific claims.", {}, ("No valid diagnostic was available.",))
    diagnostic = diagnostics[0]
    if diagnostic.status == "unsupported":
        return FeedbackDecision(FeedbackAction.STOP, diagnostic.diagnostic_id, diagnostic.evidence, "The requested diagnostic is not defined for the observed data.", "No change", "Preserve an honest unsupported result.", {}, diagnostic.limitations)
    if plan.scientific_objective.normalized == "exploratory_clustering":
        minimum = int(diagnostic.metrics.get("min_cluster_size", 0))
        if minimum < 2 and revision_index < max_revisions:
            return FeedbackDecision(FeedbackAction.REVISE, diagnostic.diagnostic_id, (f"minimum cluster size={minimum}",), "The exploratory partition contains a singleton cluster, so stability and separation diagnostics are fragile.", "Reduce the requested cluster count by one.", "Avoid singleton-driven diagnostics.", {"additional_steps": len(plan.ordered_steps), "compute_multiplier": 1.0}, diagnostic.limitations)
    if plan.scientific_objective.normalized == "cross_modal_association":
        effect = diagnostic.metrics.get("effect_size")
        if effect is not None and effect <= 0 and revision_index < max_revisions:
            return FeedbackDecision(FeedbackAction.REVISE, diagnostic.diagnostic_id, (f"effect_size={effect}",), "The observed association does not exceed the paired-shuffle baseline.", "Retain the same data and switch to a bounded alternative representation.", "Test whether the association is representation-sensitive.", {"additional_steps": 1}, diagnostic.limitations)
    if diagnostic.status == "warning" and revision_index >= max_revisions:
        return FeedbackDecision(FeedbackAction.STOP, diagnostic.diagnostic_id, diagnostic.evidence, "The diagnostic remains warning-level after the revision budget is exhausted.", "No further revision", "Avoid overstating adequacy.", {}, diagnostic.limitations)
    return FeedbackDecision(FeedbackAction.ACCEPT, diagnostic.diagnostic_id, diagnostic.evidence, "The objective-specific diagnostic is defined and does not trigger a bounded revision.", "No change", "Retain the validated analysis and its limitations.", {}, diagnostic.limitations)


def _revise(plan: AnalysisPlan, decision: FeedbackDecision, revision_index: int) -> AnalysisPlan:
    if plan.scientific_objective.normalized == "exploratory_clustering":
        steps = list(plan.ordered_steps)
        for index, step in enumerate(steps):
            if step.tool_id == "clustering":
                current = int(step.parameters.get("n_clusters", 3))
                if current <= 2:
                    raise ValueError("No distinct smaller cluster-count revision remains.")
                steps[index] = replace(step, parameters={**step.parameters, "n_clusters": current - 1}, rationale="Reduced cluster count after singleton-cluster diagnostic.")
        return replace(plan, plan_id=f"{plan.plan_id}:rev{revision_index}", ordered_steps=tuple(steps), rationale=plan.rationale + (decision.proposed_change,))
    raise ValueError("No deterministic revision is registered for this objective.")


def run_feedback_controller(initial_plan: AnalysisPlan, profile: DatasetProfile, assessment: ChallengeAssessment, dataset: dict[str, Any], output_dir: str | Path, *, seed: int = 2026, resources: ResourceConstraints | None = None, max_revisions: int = 2, proposal_callback: Callable[[AnalysisPlan, tuple[DiagnosticResult, ...]], AnalysisPlan] | None = None) -> dict[str, Any]:
    budget = resources or initial_plan.resource_budget
    attempts: list[AnalysisAttempt] = []
    decisions: list[FeedbackDecision] = []
    seen: set[str] = set()
    plan = initial_plan
    final_execution = None
    final_plan = None
    started = time.monotonic()
    for revision_index in range(max_revisions + 1):
        if time.monotonic() - started >= budget.max_runtime_seconds:
            decisions.append(FeedbackDecision(FeedbackAction.STOP, "total_runtime_budget", (f"elapsed_seconds={time.monotonic() - started:.3f}",), "The cumulative attempt budget is exhausted.", "Stop", "Avoid exceeding the configured total compute budget.", {"max_runtime_seconds": budget.max_runtime_seconds}, ()))
            break
        signature = _plan_signature(plan)
        if signature in seen:
            decisions.append(FeedbackDecision(FeedbackAction.STOP, "repeated_plan", ("Plan signature was already executed.",), "Repeated plans cannot provide new evidence.", "Stop", "Avoid duplicate compute.", {}, ()))
            break
        seen.add(signature)
        validation = validate_plan(plan, profile, assessment, mode="execution")
        if not validation.executable_now:
            decisions.append(FeedbackDecision(FeedbackAction.STOP, "plan_validation", tuple(issue.message for issue in validation.issues), "The plan is not executable under the current registry and budget.", "Stop", "Do not execute unavailable tools.", {}, ()))
            break
        execution = execute_plan(plan, profile, dataset, output_dir, seed=seed, resources=budget)
        diagnostics = _diagnose(plan, execution, seed=seed)
        decision = _decision(plan, diagnostics, revision_index=revision_index, max_revisions=max_revisions)
        attempts.append(AnalysisAttempt(f"attempt_{revision_index + 1}", plan.plan_id, attempts[-1].plan_id if attempts else None, decision.proposed_change if decision.action is FeedbackAction.REVISE else None, seed, "executed", execution["metrics"], diagnostics, (decision.proposed_change,)))
        decisions.append(decision)
        final_execution, final_plan = execution, plan
        if decision.action is not FeedbackAction.REVISE:
            break
        try:
            if proposal_callback is not None:
                plan = proposal_callback(plan, diagnostics)
            else:
                plan = _revise(plan, decision, revision_index + 1)
        except ValueError:
            decisions[-1] = FeedbackDecision(FeedbackAction.STOP, decision.triggering_diagnostic, decision.evidence, "No distinct registry-valid revision remains.", "Stop", "Preserve the best executed attempt.", {}, decision.remaining_limitations)
            break
    if final_execution is None:
        return {"status": "no_valid_analysis", "attempts": [item.to_dict() for item in attempts], "decisions": [item.to_dict() for item in decisions], "final_plan": None, "final_execution": None}
    return {"status": "completed", "attempts": [item.to_dict() for item in attempts], "decisions": [item.to_dict() for item in decisions], "final_plan": final_plan, "final_execution": final_execution}
