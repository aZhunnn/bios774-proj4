from __future__ import annotations

from dataclasses import replace

from biomedical_analysis_agent.challenges import assess_challenges
from biomedical_analysis_agent.contracts import EvaluationCriterion, ResourceConstraints, ToolStatus
from biomedical_analysis_agent.llm import LLMPlanningError, StructuredLLMPlanner
from biomedical_analysis_agent.objective import interpret_objective
from biomedical_analysis_agent.planning import plan_analysis
from biomedical_analysis_agent.profiling import profile_dataset
from biomedical_analysis_agent.registry import get_tool
from biomedical_analysis_agent.validation import validate_plan

from test_foundation import image_text_fixture, multiome_fixture


def _planned(objective_text: str, payload: dict, resources: ResourceConstraints | None = None):
    profile = profile_dataset(payload, dataset_type="multiome" if "rna" in payload["modalities"] else "roco")
    objective = interpret_objective(objective_text, profile)
    assessment = assess_challenges(profile, objective, resources=resources)
    return profile, objective, assessment, plan_analysis(profile, objective, assessment, resources=resources)


def test_deterministic_plans_change_with_objective_and_modality():
    profile, _, _, cluster_result = _planned("Identify cell populations", multiome_fixture())
    _, _, _, concordance_result = _planned("Assess RNA-ATAC concordance", multiome_fixture())
    assert cluster_result[0].selected_tools != concordance_result[0].selected_tools
    assert "clustering" in cluster_result[0].selected_tools
    assert "paired_projection_alignment" in concordance_result[0].selected_tools
    _, _, _, image_result = _planned("Assess image-text association", image_text_fixture())
    _, _, _, quality_result = _planned("Perform quality assessment", image_text_fixture())
    assert image_result[0].selected_tools != quality_result[0].selected_tools
    assert "image_text_association" in image_result[0].selected_tools
    assert "image_quality_summary" in quality_result[0].selected_tools


def test_incomplete_pairing_returns_explicit_unsupported_plan():
    profile, objective, assessment, result = _planned("Assess RNA-ATAC concordance", multiome_fixture(paired=False))
    plan, validation = result
    assert plan.planning_supported is False
    assert plan.unsupported_reasons
    assert validation.planning_valid is False


def test_validator_rejects_unknown_tool_parameter_dependency_cycle_and_artifact():
    profile, objective, assessment, result = _planned("Identify cell populations", multiome_fixture())
    plan, _ = result
    bad_step = replace(plan.ordered_steps[0], tool_id="not_registered", parameters={"n_components": 99999})
    bad = replace(plan, ordered_steps=(bad_step,))
    codes = {item.code for item in validate_plan(bad, profile, assessment).issues}
    assert "unknown_tool" in codes
    cycle = replace(plan.ordered_steps[0], depends_on=(plan.ordered_steps[-1].step_id,))
    cyclic = replace(plan, ordered_steps=(cycle,) + plan.ordered_steps[1:])
    assert "cyclic_dependency" in {item.code for item in validate_plan(cyclic, profile, assessment).issues}
    missing = replace(plan.ordered_steps[0], inputs=("never_produced",))
    assert "artifact_type_mismatch" in {item.code for item in validate_plan(replace(plan, ordered_steps=(missing,) + plan.ordered_steps[1:]), profile, assessment).issues}


def test_validator_rejects_parameter_range_budget_and_label_assumption():
    profile, objective, assessment, result = _planned("Identify cell populations", multiome_fixture(), ResourceConstraints(max_memory_gb=0.1))
    plan, _ = result
    assert "memory_budget" in {item.code for item in validate_plan(plan, profile, assessment).issues}
    step = replace(plan.ordered_steps[0], parameters={"not_allowed": 1})
    with_bad_parameter = replace(plan, ordered_steps=(step,) + plan.ordered_steps[1:])
    assert "unknown_parameter" in {item.code for item in validate_plan(with_bad_parameter, profile, assessment).issues}
    label_criterion = EvaluationCriterion("label_accuracy", "requires labels", requires_labels=True)
    with_label_assumption = replace(plan, evaluation_criteria=(label_criterion,))
    assert "statistical_assumption" in {item.code for item in validate_plan(with_label_assumption, profile, assessment).issues}


def test_execution_mode_rejects_planned_tools():
    profile, objective, assessment, result = _planned("Identify cell populations", multiome_fixture())
    plan, _ = result
    planned_step = replace(plan.ordered_steps[0], tool_id="svd_reduce")
    plan = replace(plan, ordered_steps=(planned_step,) + plan.ordered_steps[1:])
    validation = validate_plan(plan, profile, assessment, mode="execution")
    assert validation.planning_valid is True
    assert validation.executable_now is False
    assert "tool_unavailable" in {item.code for item in validation.issues}


def test_mock_llm_revision_and_explicit_fallback_without_code_execution():
    profile, objective, assessment, _ = _planned("Assess RNA-ATAC concordance", multiome_fixture())
    responses = iter([
        {"plan": {"plan_id": "bad", "ordered_steps": [{"step_id": "s1", "tool_id": "unknown_tool", "outputs": ["x"]}]}},
        {"plan": {"plan_id": "good", "ordered_steps": [{"step_id": "s1", "tool_id": "profile_dataset", "outputs": ["dataset_profile"]}]}},
    ])
    planner = StructuredLLMPlanner(lambda request: next(responses), max_revisions=1)
    plan, trace, validation = planner.plan(profile, objective, assessment)
    assert plan.plan_id == "good"
    assert trace.revisions == 1
    assert validation.planning_valid is True
    with_bad_transport = StructuredLLMPlanner(lambda request: {"not": "a plan"}, max_revisions=0)
    try:
        with_bad_transport.plan(profile, objective, assessment)
    except LLMPlanningError:
        pass
    else:
        raise AssertionError("Malformed structured output must fail closed")
    fallback_plan, fallback_trace, _ = StructuredLLMPlanner(deterministic_fallback=True).plan(profile, objective, assessment)
    assert fallback_trace.fallback_used is True
    assert fallback_plan.plan_id != "unsupported"
    assert get_tool("profile_dataset").status is ToolStatus.IMPLEMENTED
