import json

from biomedical_analysis_agent.basda_f5 import ScientificFeedbackProposal
from biomedical_analysis_agent.basda_f8_1 import (
    AGENT_DEFINITIONS, ComparisonProtocol, _full_actions, run_offline_comparison,
    validate_feedback_action, validate_llm_action,
)


def test_all_five_agents_are_explicit():
    assert tuple(AGENT_DEFINITIONS) == (
        "A1_deterministic", "A2_conventional_llm", "A3_independent_bayesian",
        "A4_structured_bayesian", "A5_full_basda",
    )


def test_conventional_llm_requires_exact_registered_action_and_budget():
    actions = _full_actions(12)
    valid = {"target_action_id": "full_1", "scientific_rationale": "test", "supporting_evidence_ids": ["obs:initial"]}
    assert validate_llm_action(valid, actions=actions, remaining_budget=8)["accepted"]
    invalid = {**valid, "target_action_id": "full_not_registered"}
    assert not validate_llm_action(invalid, actions=actions, remaining_budget=8)["accepted"]
    assert "unknown_registered_action" in validate_llm_action(invalid, actions=actions, remaining_budget=8)["reasons"]


def test_feedback_target_action_preserves_qualitative_non_executable_proposals():
    actions = _full_actions(12)
    proposal = ScientificFeedbackProposal(
        "p", "investigate_uncertainty", "test", ("obs:initial",), ("scrna", "scatac"),
        target_action_id="full_2",
    )
    result = validate_feedback_action(proposal, actions=actions, evidence_ids={"obs:initial"}, remaining_budget=8)
    assert result["accepted"] and result["action_already_registered"]
    qualitative = ScientificFeedbackProposal("q", "investigate_uncertainty", "test", ("obs:initial",), ("scrna", "scatac"))
    qualitative_result = validate_feedback_action(qualitative, actions=actions, evidence_ids={"obs:initial"}, remaining_budget=8)
    assert qualitative_result["accepted"] and qualitative_result["target_action_id"] is None


def test_offline_five_agent_comparison_is_paired_and_isolated(tmp_path):
    manifest = run_offline_comparison(tmp_path, replicates=2, seed=20261129)
    assert manifest["provider_calls"] == 0
    rows = json.loads((tmp_path / "paired_replicate_results.json").read_text())
    assert len(rows) == 10
    assert {row["replicate"] for row in rows} == {0, 1}
    assert {row["agent_id"] for row in rows} == set(AGENT_DEFINITIONS)
    assert all(row["reference_optimum"] for row in rows)
    assert all(row["final_recommendation_provenance"] for row in rows)
    assert all(row["llm"]["requests"] == 0 for row in rows if row["agent_id"] != "A2_conventional_llm")
    assert all(row["llm"]["requests"] == 0 for row in rows if row["agent_id"] == "A5_full_basda")
    assert json.loads((tmp_path / "offline_verification.json").read_text())["shared_initial_evidence"]


def test_protocol_primary_budget_and_subset_contract():
    protocol = ComparisonProtocol()
    assert protocol.primary_budget == 8
    assert (protocol.calibration_cells, protocol.adaptive_cells, protocol.final_cells) == (64, 320, 128)
    assert protocol.max_features == 500
