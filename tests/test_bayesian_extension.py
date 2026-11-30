import numpy as np
import pytest

from biomedical_analysis_agent.bayesian_extension import (
    BayesianPriorSpecification,
    BayesianScientificStrategyController,
    CandidatePosteriorState,
    DiagnosticEvaluationProtocol,
    FinalScientificStrategySelection,
    ScientificStrategyCandidate,
    ScientificUtilitySpecification,
    StrategyEvaluationResult,
    evaluate_common_protocol,
    llm_candidates_to_scientific_candidates,
    synthetic_multiome_fixture,
    run_bayesian_experiment,
)


def test_normal_conjugate_update_and_variance_reduction():
    prior = BayesianPriorSpecification()
    state = CandidatePosteriorState.from_prior("a", prior)
    updated = state.update({"performance": 0.8}, prior).diagnostics["performance"]
    expected_variance = 1 / (1 / 0.25**2 + 1 / 0.20**2)
    expected_mean = expected_variance * (0.5 / 0.25**2 + 0.8 / 0.20**2)
    assert updated.mean == pytest.approx(expected_mean)
    assert updated.variance == pytest.approx(expected_variance)
    assert updated.variance < 0.25**2
    assert updated.observation_count == 1


def test_candidate_and_diagnostic_dimensions_are_independent():
    prior = BayesianPriorSpecification()
    a = CandidatePosteriorState.from_prior("a", prior).update({"performance": 0.9}, prior)
    b = CandidatePosteriorState.from_prior("b", prior)
    assert b.diagnostics["performance"].mean == 0.5
    assert a.diagnostics["robustness"].mean == 0.5
    assert a.diagnostics["performance"].observation_count == 1


def test_utility_validation_cost_and_clipping():
    with pytest.raises(ValueError):
        ScientificUtilitySpecification(0.5, 0.5, 0.1).validate()
    prior = BayesianPriorSpecification()
    state = CandidatePosteriorState.from_prior("a", prior)
    utility = ScientificUtilitySpecification(total_budget=10)
    assert utility.expected_utility(state, 2) == pytest.approx(0.5 - 0.1 * 2 / 10)
    assert utility.sampled_utility({"performance": 2, "robustness": -1, "stability": 0.5}, 0) == pytest.approx(0.4 + 0 + 0.15)


def _candidate(cid):
    # Controller tests use an evaluator and do not execute this placeholder plan.
    from biomedical_analysis_agent.contracts import AnalysisPlan, ResourceConstraints, ScientificObjective
    objective = ScientificObjective("x", "exploratory_clustering", executable=True)
    plan = AnalysisPlan(cid, objective, cid, (), (), (), (), (), (), (), ResourceConstraints(), (), planning_supported=True)
    return ScientificStrategyCandidate(cid, cid, plan, (), "exploratory_clustering", configured_cost=1)


def test_reproducible_thompson_sampling_exploration_and_repeat():
    candidates = tuple(_candidate(x) for x in ("a", "b", "c"))
    protocol = DiagnosticEvaluationProtocol()
    prior = BayesianPriorSpecification()
    utility = ScientificUtilitySpecification(total_budget=5)

    def evaluator(candidate, *args, **kwargs):
        return StrategyEvaluationResult(candidate.candidate_id, {"performance": 0.9 if candidate.candidate_id == "a" else 0.2, "robustness": 0.8, "stability": 0.8}, {}, 0.01, True)

    profile, dataset = synthetic_multiome_fixture()
    # Make compatibility local to this test independent of the placeholder plans.
    controller = BayesianScientificStrategyController(candidates, protocol, prior, utility, seed=7)
    controller.assess_compatibility = lambda profile, remaining_budget, objective=None: tuple(
        __import__("biomedical_analysis_agent.bayesian_extension", fromlist=["ScientificCompatibilityAssessment"]).ScientificCompatibilityAssessment(c.candidate_id, True, True, True, True, "verified", True, c.configured_cost <= remaining_budget, c.configured_cost <= remaining_budget, ()) for c in candidates
    )
    trace, selection = controller.run(profile, dataset, "/tmp", objective="exploratory_clustering", evaluator=evaluator)
    assert [d.candidate_id for d in trace.decisions[:3]] == ["a", "b", "c"]
    assert trace.decisions[3].reason == "posterior_thompson_sampling"
    assert selection.candidate_id in {"a", "b", "c"}


def test_synthetic_execution_has_updates_budget_and_final_selection(tmp_path):
    profile, dataset = synthetic_multiome_fixture(seed=3)
    result = run_bayesian_experiment(profile, dataset, tmp_path, seed=3, budget=5)
    trace = result["trace"]
    assert trace.status == "completed"
    assert len(trace.decisions) >= 3
    assert any(d.reason == "posterior_thompson_sampling" for d in trace.decisions)
    assert result["selection"].candidate_id in {d.candidate_id for d in trace.decisions if d.status == "executed"}
    assert any(item["evaluation"].get("evidence") for item in trace.posterior_history)


def test_missing_evidence_does_not_update_or_select_unevaluated():
    candidates = tuple(_candidate(x) for x in ("a", "b"))
    utility = ScientificUtilitySpecification(total_budget=2)
    controller = BayesianScientificStrategyController(candidates, DiagnosticEvaluationProtocol(), BayesianPriorSpecification(), utility)
    profile, dataset = synthetic_multiome_fixture()
    controller.assess_compatibility = lambda profile, remaining_budget, objective=None: tuple(
        __import__("biomedical_analysis_agent.bayesian_extension", fromlist=["ScientificCompatibilityAssessment"]).ScientificCompatibilityAssessment(c.candidate_id, True, True, True, True, "verified", True, True, True, ()) for c in candidates
    )
    def evaluator(candidate, *args, **kwargs):
        return StrategyEvaluationResult(candidate.candidate_id, {}, {}, 0.01, False, "missing")
    trace, selection = controller.run(profile, dataset, "/tmp", evaluator=evaluator)
    assert selection.candidate_id is None
    assert all(v["performance"]["observation_count"] == 0 for v in trace.posterior_history[-1]["posterior"].values())


def test_deserialized_llm_rna_plan_executes_through_common_evaluation(tmp_path):
    profile, dataset = synthetic_multiome_fixture(seed=17, n_cells=30, n_features=12)
    from biomedical_analysis_agent.contracts import ScientificObjective
    objective = ScientificObjective("Create a stable RNA embedding and exploratory clusters.", "exploratory_clustering", ("cluster_assignments",), pairing_requirement="not_required", executable=True)
    raw = [{
        "candidate_id": "cand_rna_pca50_k4_embedding",
        "description": "RNA PCA clustering",
        "analysis_plan": {
            "plan_id": "saved-llm-plan",
            "strategy": "RNA PCA",
            "rationale": "Use the RNA modality for PCA.",
            "assumptions": ["pca_reduce operates on the RNA modality of the profiled dataset."],
            "ordered_steps": [
                {"step_id": "s1", "tool_id": "profile_dataset", "outputs": ["dataset_profile"], "evaluation_criteria": "Profile the observed cells."},
                {"step_id": "s2", "tool_id": "pca_reduce", "inputs": ["dataset_profile"], "outputs": ["reduced_embedding"], "parameters": {"n_components": 4}, "evaluation_criteria": "Preserve variation."},
                {"step_id": "s3", "tool_id": "clustering", "inputs": ["reduced_embedding"], "outputs": ["cluster_assignments"], "parameters": {"n_clusters": 3}}
            ]
        },
        "required_modalities": ["scrna"],
    }]
    candidate = llm_candidates_to_scientific_candidates(raw, profile, objective)[0]
    assert candidate.analysis_plan.rationale[0] == "Use the RNA modality for PCA."
    assert candidate.analysis_plan.ordered_steps[0].evaluation_criteria == ("Profile the observed cells.",)
    assert [step.tool_id for step in candidate.analysis_plan.ordered_steps] == ["profile_dataset", "rna_normalize", "pca_reduce", "clustering"]
    execution = __import__("biomedical_analysis_agent.execution", fromlist=["execute_plan"]).execute_plan(candidate.analysis_plan, profile, dataset, tmp_path, seed=17)
    result = evaluate_common_protocol(candidate, execution, profile, dataset, DiagnosticEvaluationProtocol(), seed=17, resources=candidate.analysis_plan.resource_budget)
    assert result.success is True
    assert execution["context"].artifacts["cluster_assignments"].value["labels"] is not None
    assert set(result.evidence) == {"performance", "robustness", "stability"}
