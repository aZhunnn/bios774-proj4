"""Deterministic interpretation of scientific questions."""

from __future__ import annotations

import re

from .contracts import DatasetProfile, Evidence, ScientificObjective


_RULES = (
    ("quality_assessment", ("quality", "qc", "quality control", "assess data")),
    ("cross_modal_association", ("concordance", "association", "correlat", "integrat", "cross-modal", "cross modal")),
    ("exploratory_clustering", ("cluster", "cell populations", "subpopulation", "heterogeneity")),
    ("group_comparison", ("compare", "differential", "between groups", "group comparison")),
    ("predictive_modeling", ("predict", "classification", "classifier", "forecast")),
    ("dimensionality_reduction", ("embedding", "visuali", "dimension reduction")),
)


def _find_grouping(text: str) -> str | None:
    match = re.search(r"(?:groups?|conditions?|by)\s+([a-z][a-z0-9_-]*)", text)
    return match.group(1) if match else None


def interpret_objective(raw_text: str, profile: DatasetProfile) -> ScientificObjective:
    text = " ".join(raw_text.lower().split())
    matches = [(name, phrases) for name, phrases in _RULES if any(phrase in text for phrase in phrases)]
    normalized = matches[0][0] if matches else "exploratory_analysis"
    assumptions: list[str] = []
    outcomes: list[str] = []
    grouping = _find_grouping(text)
    label_requirement = "not_required"
    pairing_requirement = "not_required"
    if normalized == "exploratory_clustering":
        outcomes.extend(("cluster_assignments", "embedding_or_distance_diagnostics"))
    elif normalized == "cross_modal_association":
        outcomes.append("cross_modal_association_metrics")
        if any(term in text for term in ("cluster", "cell populations", "subpopulation", "heterogeneity")):
            outcomes.append("cluster_assignments")
        pairing_requirement = "required"
    elif normalized == "group_comparison":
        outcomes.append("group_comparison_statistics")
        grouping = grouping or "unspecified_grouping_variable"
        label_requirement = "required"
    elif normalized == "predictive_modeling":
        outcomes.append("held_out_predictive_metrics")
        label_requirement = "required"
    elif normalized == "quality_assessment":
        outcomes.append("quality_control_metrics")
        if any(term in text for term in ("relationship", "association", "cross-modal", "cross modal")):
            outcomes.append("cross_modal_association_metrics")
    else:
        outcomes.append("descriptive_summary")
    if pairing_requirement == "required" and profile.pairing.status not in {"exact", "partial"}:
        assumptions.append("No verified pairing is available for the requested cross-modal objective.")
    if label_requirement == "required" and profile.labels_available is not True:
        assumptions.append("Required outcome labels or grouping metadata were not observed.")
    executable = not assumptions and normalized != "exploratory_analysis"
    evidence = (Evidence("objective_text", f"Matched objective vocabulary for '{normalized}'."),)
    return ScientificObjective(raw_text, normalized, tuple(outcomes), grouping, label_requirement, pairing_requirement, executable, tuple(assumptions), evidence)
