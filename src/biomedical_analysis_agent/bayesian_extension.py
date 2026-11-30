"""Experimental Bayesian scientific strategy selection.

This module is deliberately isolated from the Project 4 default workflow.  Its
Normal posteriors are working decision-model posteriors for normalized
diagnostics, not calibrated posterior distributions for biological effects.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .contracts import (
    AnalysisPlan, AnalysisStep, ChallengeAssessment, DatasetProfile,
    ScientificObjective, ResourceConstraints, jsonable,
)
from .execution import execute_plan
from .llm import analysis_plan_from_mapping, LLMPlanningError
from .planning import plan_analysis
from .validation import validate_plan


DIAGNOSTICS = ("performance", "robustness", "stability")


@dataclass(frozen=True)
class ScientificStrategyCandidate:
    candidate_id: str
    description: str
    analysis_plan: AnalysisPlan
    required_modalities: tuple[str, ...]
    scientific_objective: str
    required_assumptions: tuple[str, ...] = ()
    configured_cost: float = 1.0


@dataclass(frozen=True)
class DiagnosticEvaluationProtocol:
    reference_representation: str = "fixed_paired_rna_atac_pca"
    perturbation_fraction: float = 0.8
    perturbation_seeds: tuple[int, ...] = (11, 29)
    stability_seeds: tuple[int, ...] = (41, 53)
    min_cluster_size: int = 2
    silhouette_normalization: str = "(silhouette + 1) / 2"
    ari_normalization: str = "(ARI + 1) / 2"
    limitation: str = "The fixed reference representation is an analytical preference, not biological ground truth."


@dataclass(frozen=True)
class ScientificCompatibilityAssessment:
    candidate_id: str
    local_plan_valid: bool
    executable_tools: bool
    modalities_available: bool
    objective_compatible: bool
    assumptions_status: str  # verified, known_incompatible, unverified
    protocol_supported: bool
    budget_feasible: bool
    eligible: bool
    exclusion_reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class BayesianPriorSpecification:
    prior_mean: float = 0.5
    prior_standard_deviation: float = 0.25
    observation_standard_deviation: float = 0.20

    def validate(self) -> None:
        if self.prior_standard_deviation <= 0 or self.observation_standard_deviation <= 0:
            raise ValueError("Prior and observation standard deviations must be positive.")


@dataclass(frozen=True)
class DiagnosticPosteriorState:
    mean: float
    variance: float
    observation_count: int = 0

    @property
    def standard_deviation(self) -> float:
        return float(np.sqrt(self.variance))

    def update(self, observation: float, observation_variance: float) -> "DiagnosticPosteriorState":
        if not np.isfinite(observation) or observation_variance <= 0:
            raise ValueError("Diagnostic observation must be finite and variance positive.")
        variance = 1.0 / (1.0 / self.variance + 1.0 / observation_variance)
        mean = variance * (self.mean / self.variance + observation / observation_variance)
        return DiagnosticPosteriorState(float(mean), float(variance), self.observation_count + 1)


@dataclass(frozen=True)
class CandidatePosteriorState:
    candidate_id: str
    diagnostics: Mapping[str, DiagnosticPosteriorState]

    @classmethod
    def from_prior(cls, candidate_id: str, prior: BayesianPriorSpecification) -> "CandidatePosteriorState":
        prior.validate()
        state = DiagnosticPosteriorState(prior.prior_mean, prior.prior_standard_deviation ** 2)
        return cls(candidate_id, {name: state for name in DIAGNOSTICS})

    def update(self, evidence: Mapping[str, float], prior: BayesianPriorSpecification) -> "CandidatePosteriorState":
        updated = dict(self.diagnostics)
        observation_variance = prior.observation_standard_deviation ** 2
        for name, value in evidence.items():
            if name not in DIAGNOSTICS:
                raise ValueError(f"Unknown diagnostic dimension: {name}")
            updated[name] = updated[name].update(float(value), observation_variance)
        return replace(self, diagnostics=updated)


@dataclass(frozen=True)
class ScientificUtilitySpecification:
    performance_weight: float = 0.4
    robustness_weight: float = 0.3
    stability_weight: float = 0.3
    cost_penalty: float = 0.10
    total_budget: float = 5.0
    out_of_range_policy: str = "clip_normalized_samples_to_[0,1]"

    @property
    def weights(self) -> Mapping[str, float]:
        return {"performance": self.performance_weight, "robustness": self.robustness_weight, "stability": self.stability_weight}

    def validate(self) -> None:
        weights = tuple(self.weights.values())
        if any(weight < 0 for weight in weights) or not np.isclose(sum(weights), 1.0):
            raise ValueError("Utility weights must be nonnegative and sum to one.")
        if self.cost_penalty < 0 or self.total_budget <= 0:
            raise ValueError("Cost penalty must be nonnegative and total budget must be positive.")

    def expected_utility(self, state: CandidatePosteriorState, cost: float) -> float:
        self.validate()
        value = sum(self.weights[name] * state.diagnostics[name].mean for name in DIAGNOSTICS)
        return float(value - self.cost_penalty * cost / self.total_budget)

    def sampled_utility(self, sample: Mapping[str, float], cost: float) -> float:
        self.validate()
        value = sum(self.weights[name] * float(np.clip(sample[name], 0.0, 1.0)) for name in DIAGNOSTICS)
        return float(value - self.cost_penalty * cost / self.total_budget)


@dataclass(frozen=True)
class BayesianScientificDecision:
    iteration: int
    candidate_id: str
    reason: str
    sampled_utility: float
    posterior_expected_utility: float
    configured_cost: float
    actual_runtime_seconds: float
    remaining_budget: float
    evidence: Mapping[str, float] = field(default_factory=dict)
    status: str = "executed"
    candidate_plan: Mapping[str, Any] = field(default_factory=dict)
    prior_parameters: Mapping[str, Any] = field(default_factory=dict)
    raw_diagnostics: Mapping[str, Any] = field(default_factory=dict)
    posterior_parameters: Mapping[str, Any] = field(default_factory=dict)
    eligibility: Mapping[str, Any] = field(default_factory=dict)
    failure: str | None = None
    failure_classification: str | None = None


@dataclass(frozen=True)
class StrategyEvaluationResult:
    candidate_id: str
    evidence: Mapping[str, float]
    raw_diagnostics: Mapping[str, Any]
    runtime_seconds: float
    success: bool
    failure: str | None = None


def _classify_failure(failure: str | None) -> str:
    text = (failure or "").lower()
    if any(token in text for token in ("timeout", "temporarily", "connection", "resource temporarily")):
        return "retryable_transient_execution_failure"
    if any(token in text for token in ("cluster assignments", "upstream_step_failed", "tool_not_implemented", "artifact", "unknown parameter", "pca_reduce")):
        return "persistent_implementation_or_artifact_contract_failure"
    if any(token in text for token in ("degenerate", "incompatible", "pairing", "modality")):
        return "scientific_incompatibility_or_degeneracy"
    return "unknown_failure_requiring_investigation"


@dataclass(frozen=True)
class BayesianScientificExecutionTrace:
    decisions: tuple[BayesianScientificDecision, ...]
    posterior_history: tuple[Mapping[str, Any], ...]
    compatibility_assessments: tuple[ScientificCompatibilityAssessment, ...]
    status: str
    initial_exploration_count: int


@dataclass(frozen=True)
class FinalScientificStrategySelection:
    candidate_id: str | None
    posterior_expected_utilities: Mapping[str, float]
    rationale: str
    evaluated_candidates: tuple[str, ...]


def _state_dict(states: Mapping[str, CandidatePosteriorState]) -> dict[str, Any]:
    return {cid: {name: {"mean": s.mean, "variance": s.variance, "standard_deviation": s.standard_deviation, "observation_count": s.observation_count} for name, s in state.diagnostics.items()} for cid, state in states.items()}


def _cluster_labels(execution: Mapping[str, Any]) -> np.ndarray:
    context = execution.get("context")
    artifact = context.artifacts.get("cluster_assignments") if context is not None else None
    if artifact is None:
        failures = [item for item in execution.get("trace", ()) if item.get("status") in {"failed", "skipped"}]
        detail = "; ".join(f"{item.get('step_id')}: {item.get('failure')}" for item in failures)
        raise ValueError("Execution did not produce cluster assignments." + (f" Executor trace: {detail}" if detail else ""))
    labels = artifact.value.get("labels") if isinstance(artifact.value, Mapping) else artifact.value
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(np.unique(labels)) < 2:
        raise ValueError("Degenerate cluster assignments.")
    return labels


def _subset_dataset(dataset: Mapping[str, Any], indices: np.ndarray) -> dict[str, Any]:
    result = dict(dataset)
    for key in ("rna", "atac"):
        if key in result:
            result[key] = result[key][indices]
    result["sample_ids"] = tuple(np.asarray(result.get("sample_ids", np.arange(len(indices))))[indices]) if "sample_ids" in result else tuple(str(x) for x in indices)
    return result


def evaluate_common_protocol(candidate: ScientificStrategyCandidate, execution: Mapping[str, Any], profile: DatasetProfile, dataset: Mapping[str, Any], protocol: DiagnosticEvaluationProtocol, *, seed: int, resources: ResourceConstraints) -> StrategyEvaluationResult:
    """Evaluate all candidates in a shared paired RNA/ATAC reference and protocol."""
    started = time.monotonic()
    try:
        labels = _cluster_labels(execution)
        n = len(labels)
        if n < protocol.min_cluster_size * 2 or min(np.bincount(labels.astype(int))) < protocol.min_cluster_size:
            raise ValueError("Cluster degeneracy or insufficient observations.")
        from sklearn.decomposition import PCA
        from sklearn.metrics import adjusted_rand_score, silhouette_score
        rna = dataset.get("rna")
        atac = dataset.get("atac")
        if rna is None or atac is None:
            raise ValueError("Common paired reference requires RNA and ATAC matrices.")
        rna_array = rna.toarray() if hasattr(rna, "toarray") else np.asarray(rna)
        atac_array = atac.toarray() if hasattr(atac, "toarray") else np.asarray(atac)
        width = min(rna_array.shape[1], 64) + min(atac_array.shape[1], 64)
        reference_input = np.concatenate((rna_array[:, :min(rna_array.shape[1], 64)], atac_array[:, :min(atac_array.shape[1], 64)]), axis=1)
        reference = PCA(n_components=min(8, reference_input.shape[0] - 1, reference_input.shape[1]), random_state=17).fit_transform(reference_input)
        silhouette = float(silhouette_score(reference, labels))
        evidence = {"performance": float(np.clip((silhouette + 1.0) / 2.0, 0.0, 1.0))}
        perturbation_scores, stability_scores = [], []
        for offset, fraction in enumerate((protocol.perturbation_fraction, protocol.perturbation_fraction)):
            rng = np.random.default_rng(protocol.perturbation_seeds[offset])
            keep = np.sort(rng.choice(n, max(protocol.min_cluster_size * 2, int(n * fraction)), replace=False))
            perturbed = execute_plan(candidate.analysis_plan, profile, _subset_dataset(dataset, keep), Path(resources.__dict__.get("output_dir", ".")), seed=protocol.perturbation_seeds[offset], resources=resources)
            perturbed_labels = _cluster_labels(perturbed)
            perturbation_scores.append((adjusted_rand_score(labels[keep], perturbed_labels) + 1.0) / 2.0)
        for repeat_seed in protocol.stability_seeds:
            repeated = execute_plan(candidate.analysis_plan, profile, dataset, Path(resources.__dict__.get("output_dir", ".")), seed=repeat_seed, resources=resources)
            stability_scores.append((adjusted_rand_score(labels, _cluster_labels(repeated)) + 1.0) / 2.0)
        evidence["robustness"] = float(np.mean(perturbation_scores))
        evidence["stability"] = float(np.mean(stability_scores))
        return StrategyEvaluationResult(candidate.candidate_id, evidence, {"silhouette_common_reference": silhouette, "perturbation_scores": perturbation_scores, "stability_scores": stability_scores, "reference_width": width, "protocol": jsonable(protocol)}, time.monotonic() - started, True)
    except Exception as exc:
        return StrategyEvaluationResult(candidate.candidate_id, {}, {}, time.monotonic() - started, False, f"{type(exc).__name__}: {exc}")


def make_multiome_candidates(profile: DatasetProfile, objective: ScientificObjective, assessment: ChallengeAssessment, *, resources: ResourceConstraints | None = None) -> tuple[ScientificStrategyCandidate, ...]:
    resources = resources or assessment.resource_constraints
    base, validation = plan_analysis(profile, objective, assessment, resources=resources)
    if not validation.planning_valid:
        return ()
    def candidate(cid: str, description: str, selected: str, pca_inputs: tuple[str, ...], *, components: int, clusters: int, cost: float) -> ScientificStrategyCandidate:
        representation_steps = [AnalysisStep("s02_rna", "rna_normalize", "Create bounded RNA representation.", inputs=("dataset_profile",), outputs=("rna_embedding",), depends_on=("s01_profile",), parameters={"max_features": min(2000, resources.max_features_inspected)})] if "rna_embedding" in pca_inputs else []
        if "atac_embedding" in pca_inputs or not pca_inputs:
            representation_steps.append(AnalysisStep("s02_atac", "atac_tfidf_lsi", "Create sparse ATAC LSI representation.", inputs=("dataset_profile",), outputs=("atac_embedding",), depends_on=("s01_profile",), parameters={"n_components": components}))
        steps = (
            AnalysisStep("s01_profile", "profile_dataset", "Confirm modality dimensions.", outputs=("dataset_profile",)),
            *tuple(representation_steps),
        )
        if pca_inputs:
            steps += (AnalysisStep("s03_reduce", "pca_reduce", "Construct prespecified candidate representation.", inputs=pca_inputs, outputs=("reduced_embedding",), depends_on=tuple(step.step_id for step in representation_steps), parameters={"n_components": components}), AnalysisStep("s04_cluster", "clustering", "Generate exploratory assignments.", inputs=("reduced_embedding",), outputs=("cluster_assignments",), depends_on=("s03_reduce",), parameters={"n_clusters": clusters}))
        else:
            steps += (AnalysisStep("s03_cluster", "clustering", "Generate exploratory assignments.", inputs=("atac_embedding",), outputs=("cluster_assignments",), depends_on=tuple(step.step_id for step in representation_steps), parameters={"n_clusters": clusters}),)
        plan = replace(base, plan_id=f"bayesian:{cid}", strategy=description, rationale=base.rationale + ("Candidate is a registered executable alternative for the experimental Bayesian controller.",), ordered_steps=steps, selected_tools=tuple(dict.fromkeys(step.tool_id for step in steps)), expected_outputs=tuple(output for step in steps for output in step.outputs), expected_visualizations=(), assumptions=objective.assumptions, planning_supported=True, unsupported_reasons=())
        return ScientificStrategyCandidate(cid, description, plan, ("scrna",) if selected == "rna_normalize" else ("scatac",) if selected == "atac_tfidf_lsi" else ("scrna", "scatac"), objective.normalized, configured_cost=cost)
    return (candidate("rna_pca_kmeans", "RNA-only PCA followed by K-means", "rna_normalize", ("rna_embedding",), components=8, clusters=3, cost=1.0), candidate("atac_lsi_kmeans", "ATAC-only LSI followed by K-means", "atac_tfidf_lsi", (), components=8, clusters=3, cost=1.1), candidate("joint_pca_kmeans", "Joint RNA/ATAC representation followed by K-means", "rna_normalize", ("rna_embedding", "atac_embedding"), components=8, clusters=3, cost=1.5), candidate("joint_alt_kmeans", "Alternative joint representation configuration", "rna_normalize", ("rna_embedding", "atac_embedding"), components=4, clusters=4, cost=1.7))


class BayesianScientificStrategyController:
    def __init__(self, candidates: Sequence[ScientificStrategyCandidate], protocol: DiagnosticEvaluationProtocol, prior: BayesianPriorSpecification, utility: ScientificUtilitySpecification, *, seed: int = 2026, initial_exploration: bool = True, max_decisions: int = 50):
        self.candidates = tuple(candidates); self.protocol = protocol; self.prior = prior; self.utility = utility; self.seed = seed; self.initial_exploration = initial_exploration
        self.max_decisions = max_decisions
        self.rng = np.random.default_rng(seed)

    def assess_compatibility(self, profile: DatasetProfile, remaining_budget: float, *, objective: str | None = None) -> tuple[ScientificCompatibilityAssessment, ...]:
        result = []
        types = {item.modality_type for item in profile.modalities}
        for candidate in self.candidates:
            validation = validate_plan(candidate.analysis_plan, profile, mode="execution")
            reasons = []
            modalities = set(candidate.required_modalities).issubset(types)
            if not validation.planning_valid: reasons.append("local_plan_validation_failed")
            if not validation.executable_now: reasons.append("required_tool_not_executable")
            if not modalities: reasons.append("required_modality_unavailable")
            if objective is not None and candidate.scientific_objective != objective: reasons.append("scientific_objective_incompatible")
            if candidate.required_assumptions: reasons.append("assumptions_unverified")
            if candidate.configured_cost > remaining_budget: reasons.append("cost_exceeds_remaining_budget")
            result.append(ScientificCompatibilityAssessment(candidate.candidate_id, validation.planning_valid, validation.executable_now, modalities, objective is None or candidate.scientific_objective == objective, "unverified" if candidate.required_assumptions else "verified", True, candidate.configured_cost <= remaining_budget, not reasons, tuple(reasons)))
        return tuple(result)

    def run(self, profile: DatasetProfile, dataset: Mapping[str, Any], output_dir: str | Path, *, objective: str | None = None, evaluator: Callable[..., StrategyEvaluationResult] = evaluate_common_protocol) -> tuple[BayesianScientificExecutionTrace, FinalScientificStrategySelection]:
        self.utility.validate(); self.prior.validate()
        states = {candidate.candidate_id: CandidatePosteriorState.from_prior(candidate.candidate_id, self.prior) for candidate in self.candidates}
        remaining = self.utility.total_budget; decisions = []; history = []; evaluated: set[str] = set(); persistent_failed: set[str] = set(); retry_counts: dict[str, int] = {}; failures = 0; iteration = 0
        assessments = self.assess_compatibility(profile, remaining, objective=objective)
        while remaining > 0 and iteration < self.max_decisions:
            eligible = [c for c in self.candidates if c.candidate_id not in persistent_failed and next(a for a in assessments if a.candidate_id == c.candidate_id).eligible and c.configured_cost <= remaining]
            unseen = [c for c in eligible if c.candidate_id not in evaluated]
            if self.initial_exploration and unseen: chosen = unseen[0]; reason = "initial_exploration"
            elif eligible:
                samples = {c.candidate_id: {name: float(self.rng.normal(states[c.candidate_id].diagnostics[name].mean, states[c.candidate_id].diagnostics[name].standard_deviation)) for name in DIAGNOSTICS} for c in eligible}
                utilities = {c.candidate_id: self.utility.sampled_utility(samples[c.candidate_id], c.configured_cost) for c in eligible}
                chosen = max(eligible, key=lambda c: utilities[c.candidate_id]); reason = "posterior_thompson_sampling"
            else: break
            iteration += 1; started = time.monotonic()
            execution = None
            try:
                if evaluator is evaluate_common_protocol:
                    execution = execute_plan(chosen.analysis_plan, profile, dataset, output_dir, seed=self.seed + iteration, resources=ResourceConstraints(max_steps=chosen.analysis_plan.resource_budget.max_steps, max_runtime_seconds=max(1, int(remaining * 60))))
                    result = evaluator(chosen, execution, profile, dataset, self.protocol, seed=self.seed + iteration, resources=chosen.analysis_plan.resource_budget)
                else:
                    result = evaluator(chosen, None, profile, dataset, self.protocol, seed=self.seed + iteration, resources=chosen.analysis_plan.resource_budget)
            except Exception as exc:
                result = StrategyEvaluationResult(chosen.candidate_id, {}, {}, time.monotonic() - started, False, f"{type(exc).__name__}: {exc}")
            remaining -= chosen.configured_cost; evaluated.add(chosen.candidate_id)
            sampled = {name: float(self.rng.normal(states[chosen.candidate_id].diagnostics[name].mean, states[chosen.candidate_id].diagnostics[name].standard_deviation)) for name in DIAGNOSTICS}
            prior_parameters = {name: {"mean": states[chosen.candidate_id].diagnostics[name].mean, "variance": states[chosen.candidate_id].diagnostics[name].variance} for name in DIAGNOSTICS}
            if result.success:
                states[chosen.candidate_id] = states[chosen.candidate_id].update(result.evidence, self.prior)
            classification = None if result.success else _classify_failure(result.failure)
            if not result.success:
                failures += 1
                retry_counts[chosen.candidate_id] = retry_counts.get(chosen.candidate_id, 0) + 1
                if classification != "retryable_transient_execution_failure" or retry_counts[chosen.candidate_id] > 1:
                    persistent_failed.add(chosen.candidate_id)
            eligibility = next(a for a in assessments if a.candidate_id == chosen.candidate_id)
            decisions.append(BayesianScientificDecision(iteration, chosen.candidate_id, reason, self.utility.sampled_utility(sampled, chosen.configured_cost), self.utility.expected_utility(states[chosen.candidate_id], chosen.configured_cost), chosen.configured_cost, result.runtime_seconds, remaining, result.evidence, "executed" if result.success else "failed", chosen.analysis_plan.to_dict(), prior_parameters, result.raw_diagnostics, {name: {"mean": states[chosen.candidate_id].diagnostics[name].mean, "variance": states[chosen.candidate_id].diagnostics[name].variance} for name in DIAGNOSTICS}, jsonable(eligibility), result.failure, classification))
            history.append({"iteration": iteration, "candidate_id": chosen.candidate_id, "posterior": _state_dict(states), "evaluation": jsonable(result)})
            if len(persistent_failed) >= 2: break
            assessments = self.assess_compatibility(profile, remaining, objective=objective)
        expected = {c.candidate_id: self.utility.expected_utility(states[c.candidate_id], c.configured_cost) for c in self.candidates if c.candidate_id in evaluated and any(d.candidate_id == c.candidate_id and d.status == "executed" for d in decisions)}
        selected = max(expected, key=expected.get) if expected else None
        selection = FinalScientificStrategySelection(selected, expected, "Selected by posterior expected utility among successfully evaluated, scientifically eligible candidates." if selected else "No candidate was successfully evaluated.", tuple(sorted(evaluated)))
        status = "completed" if selected else "no_successful_evaluation"
        return BayesianScientificExecutionTrace(tuple(decisions), tuple(history), assessments, status, min(len(self.candidates), len([d for d in decisions if d.reason == "initial_exploration"]))), selection


def write_bayesian_artifacts(output_dir: str | Path, trace: BayesianScientificExecutionTrace, selection: FinalScientificStrategySelection, *, candidates: Sequence[ScientificStrategyCandidate], protocol: DiagnosticEvaluationProtocol, prior: BayesianPriorSpecification, utility: ScientificUtilitySpecification) -> None:
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    artifacts = {"candidate_strategies.json": [jsonable(c) for c in candidates], "compatibility_assessments.json": [jsonable(a) for a in trace.compatibility_assessments], "diagnostic_protocol.json": jsonable(protocol), "prior_specification.json": jsonable(prior), "utility_specification.json": jsonable(utility), "bayesian_decisions.json": [jsonable(d) for d in trace.decisions], "posterior_history.json": list(trace.posterior_history), "evaluation_history.json": list(trace.posterior_history), "budget_history.json": [{"iteration": d.iteration, "remaining_budget": d.remaining_budget, "configured_cost": d.configured_cost} for d in trace.decisions], "final_selection.json": jsonable(selection), "run_manifest.json": {"mode": "bayesian_experimental", "status": trace.status, "deterministic_fixture": True, "limitations": ["Working decision-model posteriors are not calibrated biological-effect posteriors.", "Exploratory clusters are not validated biological cell types."]}}
    for name, value in artifacts.items(): (output / name).write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def run_bayesian_experiment(profile: DatasetProfile, dataset: Mapping[str, Any], output_dir: str | Path, *, seed: int = 2026, budget: float = 5.0, prior: BayesianPriorSpecification | None = None, utility: ScientificUtilitySpecification | None = None) -> dict[str, Any]:
    """Run the explicit experimental controller using deterministic candidate fixtures."""
    objective = ScientificObjective("Identify stable and robust exploratory cellular subpopulations using paired RNA and ATAC measurements.", "exploratory_clustering", ("cluster_assignments", "embedding_or_distance_diagnostics"), pairing_requirement="required", executable=True)
    resources = ResourceConstraints(max_steps=20, max_runtime_seconds=300, max_candidates=4)
    assessment = ChallengeAssessment(objective, (), resources)
    candidates = make_multiome_candidates(profile, objective, assessment, resources=resources)
    protocol = DiagnosticEvaluationProtocol()
    utility = utility or ScientificUtilitySpecification(total_budget=budget)
    controller = BayesianScientificStrategyController(candidates, protocol, prior or BayesianPriorSpecification(), utility, seed=seed)
    trace, selection = controller.run(profile, dataset, output_dir, objective=objective.normalized)
    write_bayesian_artifacts(output_dir, trace, selection, candidates=candidates, protocol=protocol, prior=prior or BayesianPriorSpecification(), utility=utility)
    return {"trace": trace, "selection": selection, "candidates": candidates}


def llm_candidates_to_scientific_candidates(raw_candidates: Sequence[Mapping[str, Any]], profile: DatasetProfile, objective: ScientificObjective) -> tuple[ScientificStrategyCandidate, ...]:
    """Convert already locally validated LLM proposals into controller candidates."""
    candidates = []
    available_modalities = {item.modality_type for item in profile.modalities}
    for item in raw_candidates:
        raw_plan = item.get("plan", item.get("analysis_plan"))
        plan = raw_plan if isinstance(raw_plan, AnalysisPlan) else analysis_plan_from_mapping(raw_plan, objective)
        declared = item.get("required_modalities")
        if declared:
            required = tuple(dict.fromkeys(str(value) for value in declared))
            tools = {step.tool_id for step in plan.ordered_steps}
            # Older saved artifacts used "all available modalities" as a
            # fallback when the LLM omitted this optional field.  Do not let
            # that fallback relabel an explicitly RNA-only plan as joint.
            if set(required) == {"scrna", "scatac"} and "atac_tfidf_lsi" not in tools and any("rna" in value.lower() for value in plan.assumptions):
                required = ("scrna",)
        else:
            tools = {step.tool_id for step in plan.ordered_steps}
            required_set = set()
            if "rna_normalize" in tools or any("rna" in value.lower() for value in plan.assumptions):
                required_set.add("scrna")
            if "atac_tfidf_lsi" in tools or any("atac" in value.lower() for value in plan.assumptions):
                required_set.add("scatac")
            if not required_set:
                raise LLMPlanningError(f"Candidate {item.get('candidate_id')} has ambiguous modality semantics.")
            required = tuple(sorted(required_set & available_modalities))
        candidates.append(ScientificStrategyCandidate(str(item["candidate_id"]), str(item.get("description", item["candidate_id"])), plan, required, objective.normalized, configured_cost=float(item.get("configured_cost", 1.0))))
    return tuple(candidates)


def run_live_llm_bayesian_experiment(profile: DatasetProfile, dataset: Mapping[str, Any], output_dir: str | Path, *, objective: ScientificObjective, assessment: ChallengeAssessment, llm_planner: Any, seed: int = 2026, budget: float = 10.0, max_decisions: int = 10, prior: BayesianPriorSpecification | None = None, utility: ScientificUtilitySpecification | None = None) -> dict[str, Any]:
    """Generate candidates live, then execute only accepted registered plans."""
    protocol = DiagnosticEvaluationProtocol()
    raw_candidates, planning_trace = llm_planner.generate(profile, objective, assessment, protocol=jsonable(protocol), resources=assessment.resource_constraints)
    candidates = llm_candidates_to_scientific_candidates(raw_candidates, profile, objective)
    utility = utility or ScientificUtilitySpecification(total_budget=budget)
    controller = BayesianScientificStrategyController(candidates, protocol, prior or BayesianPriorSpecification(), utility, seed=seed, max_decisions=max_decisions)
    trace, selection = controller.run(profile, dataset, output_dir, objective=objective.normalized)
    write_bayesian_artifacts(output_dir, trace, selection, candidates=candidates, protocol=protocol, prior=prior or BayesianPriorSpecification(), utility=utility)
    output = Path(output_dir)
    (output / "live_llm_planning_trace.json").write_text(json.dumps(jsonable(planning_trace), indent=2, sort_keys=True) + "\n")
    _write_bayesian_figures(output, trace, selection)
    _write_bayesian_report(output, profile, objective, candidates, trace, selection, planning_trace)
    manifest = json.loads((output / "run_manifest.json").read_text())
    manifest.update({"mode": "bayesian_live_llm_multiome", "deterministic_fixture": False, "llm_planning_status": planning_trace.status, "max_decisions": max_decisions})
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return {"trace": trace, "selection": selection, "candidates": candidates, "planning_trace": planning_trace}


def run_saved_llm_bayesian_replay(profile: DatasetProfile, dataset: Mapping[str, Any], output_dir: str | Path, *, candidates_path: str | Path, objective: ScientificObjective, assessment: ChallengeAssessment, seed: int = 2026, budget: float = 10.0, max_decisions: int = 10, prior: BayesianPriorSpecification | None = None, utility: ScientificUtilitySpecification | None = None) -> dict[str, Any]:
    """Replay accepted candidates from disk without contacting an LLM provider."""
    saved = json.loads(Path(candidates_path).read_text())
    if not isinstance(saved, list) or not saved:
        raise ValueError("Saved candidate artifact must contain a non-empty array.")
    candidates = llm_candidates_to_scientific_candidates(saved, profile, objective)
    protocol = DiagnosticEvaluationProtocol()
    prior = prior or BayesianPriorSpecification()
    utility = utility or ScientificUtilitySpecification(total_budget=budget)
    controller = BayesianScientificStrategyController(candidates, protocol, prior, utility, seed=seed, max_decisions=max_decisions)
    trace, selection = controller.run(profile, dataset, output_dir, objective=objective.normalized)
    write_bayesian_artifacts(output_dir, trace, selection, candidates=candidates, protocol=protocol, prior=prior, utility=utility)
    output = Path(output_dir)
    planning_trace_path = Path(candidates_path).with_name("live_llm_planning_trace.json")
    planning_trace = json.loads(planning_trace_path.read_text()) if planning_trace_path.exists() else {"status": "replayed_from_saved_candidates", "source": str(candidates_path)}
    (output / "live_llm_planning_trace.json").write_text(json.dumps(planning_trace, indent=2, sort_keys=True) + "\n")
    _write_bayesian_figures(output, trace, selection)
    _write_bayesian_report(output, profile, objective, candidates, trace, selection, type("ReplayTrace", (), {"status": "replayed_from_saved_candidates"})())
    manifest = json.loads((output / "run_manifest.json").read_text())
    manifest.update({"mode": "bayesian_saved_llm_replay", "deterministic_fixture": False, "source_candidates": str(candidates_path), "llm_api_call_made": False, "technical_repairs_applied": True})
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return {"trace": trace, "selection": selection, "candidates": candidates, "planning_trace": planning_trace}


def _write_bayesian_figures(output: Path, trace: BayesianScientificExecutionTrace, selection: FinalScientificStrategySelection) -> None:
    import matplotlib.pyplot as plt
    output.mkdir(parents=True, exist_ok=True)
    decisions = list(trace.decisions)
    candidates = sorted({d.candidate_id for d in decisions})
    colors = {cid: plt.cm.tab10(i % 10) for i, cid in enumerate(candidates)}
    fig, ax = plt.subplots(figsize=(8, 4))
    for d in decisions: ax.scatter(d.iteration, d.candidate_id, color=colors[d.candidate_id], s=70)
    ax.set(xlabel="Decision iteration", ylabel="Candidate", title="Candidate allocation")
    fig.tight_layout(); fig.savefig(output / "candidate_allocation.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True)
    for cid in candidates:
        rows = [h for h in trace.posterior_history if h["candidate_id"] == cid]
        for axis, diagnostic in zip(axes, DIAGNOSTICS):
            x = [r["iteration"] for r in rows]; y = [r["posterior"][cid][diagnostic]["mean"] for r in rows]; s = [r["posterior"][cid][diagnostic]["standard_deviation"] for r in rows]
            if x: axis.plot(x, y, marker="o", label=cid, color=colors[cid]); axis.fill_between(x, np.asarray(y)-np.asarray(s), np.asarray(y)+np.asarray(s), alpha=.12, color=colors[cid])
            axis.set_title(diagnostic); axis.set_xlabel("Iteration"); axis.set_ylabel("Working posterior mean")
    if candidates:
        axes[-1].legend(fontsize=7)
    fig.suptitle("Posterior trajectories (working decision model)"); fig.tight_layout(); fig.savefig(output / "posterior_trajectories.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4)); ax.bar(list(selection.posterior_expected_utilities), list(selection.posterior_expected_utilities.values())); ax.set_ylabel("Posterior expected utility"); ax.set_title("Final posterior expected utility"); fig.tight_layout(); fig.savefig(output / "final_expected_utility.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4)); cumulative = np.cumsum([d.configured_cost for d in decisions]); ax.plot([d.iteration for d in decisions], cumulative, marker="o"); ax.set(xlabel="Decision iteration", ylabel="Configured cost units", title="Cumulative configured budget consumption"); fig.tight_layout(); fig.savefig(output / "budget_consumption.png", dpi=150); plt.close(fig)
    raw = {cid: [d.evidence for d in decisions if d.candidate_id == cid and d.status == "executed"] for cid in candidates}
    fig, ax = plt.subplots(figsize=(8, 4));
    for cid, rows in raw.items():
        if rows: ax.scatter([r.get("performance") for r in rows], [r.get("robustness") for r in rows], label=cid, color=colors[cid])
    ax.set(xlabel="Normalized performance", ylabel="Normalized robustness", title="Observed diagnostic trade-offs")
    if any(rows for rows in raw.values()):
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(output / "diagnostic_tradeoffs.png", dpi=150); plt.close(fig)


def _write_bayesian_report(output: Path, profile: DatasetProfile, objective: ScientificObjective, candidates: Sequence[ScientificStrategyCandidate], trace: BayesianScientificExecutionTrace, selection: FinalScientificStrategySelection, planning_trace: Any) -> None:
    lines = ["# Bayesian Multiome Scientific Strategy Pilot", "", "## Scientific objective", "", objective.raw_text, "", "## Dataset and planning", "", f"Dataset type: `{profile.dataset_type}`; source: `{profile.source}`; pairing status: `{profile.pairing.status}`.", "", f"Live LLM planning status: `{planning_trace.status}`. Accepted candidates: {', '.join(c.candidate_id for c in candidates)}.", "", "## Bayesian decision trajectory", "", "| Iteration | Candidate | Allocation | Status | Cost | Remaining budget |", "|---:|---|---|---|---:|---:|"]
    lines.extend(f"| {d.iteration} | {d.candidate_id} | {d.reason} | {d.status} | {d.configured_cost:.2f} | {d.remaining_budget:.2f} |" for d in trace.decisions)
    lines += ["", "## Final selection", "", f"Selected strategy: `{selection.candidate_id}`.", "", selection.rationale, "", "Posterior uncertainty is uncertainty under the working decision model, not calibrated biological inference. Exploratory clusters are not validated cell types, and the selected strategy is not claimed to be biologically optimal.", "", "## Limitations", "", "- Shared-reference silhouette encodes an analytical preference and is not biological ground truth.", "- Perturbation and repeat evaluations can overlap; aggregated rounds are treated as observations, not individual-cell replicates.", "- Held-out biological validation is not established by this pilot.", "- Relative configured costs are not wall-clock measurements; runtime is recorded separately."]
    (output / "bayesian_multiome_report.md").write_text("\n".join(lines) + "\n")


def synthetic_multiome_fixture(*, seed: int = 2026, n_cells: int = 36, n_features: int = 24) -> tuple[DatasetProfile, dict[str, Any]]:
    """Create a paired-modality fixture for tests and the offline demonstration."""
    from .profiling import profile_dataset
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(3), n_cells // 3)
    rna = rng.poisson(1.0 + groups[:, None] * 1.5, size=(n_cells, n_features)).astype(float)
    atac = rng.poisson(1.0 + groups[:, None] * 1.0, size=(n_cells, n_features)).astype(float)
    ids = tuple(f"cell-{i}" for i in range(n_cells))
    manifest = {"modalities": {"rna": {"type": "scrna", "format": "synthetic_fixture", "sample_ids": ids, "sample_count": n_cells, "feature_count": n_features, "matrix": rna.tolist()}, "atac": {"type": "scatac", "format": "synthetic_fixture", "sample_ids": ids, "sample_count": n_cells, "feature_count": n_features, "matrix": atac.tolist()}}}
    profile = profile_dataset(manifest, dataset_type="multiome", source="synthetic_fixture")
    from scipy import sparse
    return profile, {"kind": "multiome", "rna": sparse.csr_matrix(rna), "atac": sparse.csr_matrix(atac), "sample_ids": ids, "source": "synthetic_fixture"}
