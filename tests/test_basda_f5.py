import json
import numpy as np
import pytest

from biomedical_analysis_agent.basda_f3f4 import build_posterior
from biomedical_analysis_agent.basda_f5 import (
    FeedbackSchemaError, FeedbackTransport, ScientificEvidenceState, ScientificFeedbackProposal, expand_posterior,
    normalize_feedback_modalities, parse_feedback_proposal, run_offline_f5_fixture, separate_feedback_transport_metadata, validate_feedback_proposal,
)
from biomedical_analysis_agent.llm import AnthropicTransportConfig, _anthropic_payload


def test_evidence_and_proposal_contracts_and_rejection():
    state = ScientificEvidenceState("cluster", {"summary_only": True}, ("scrna",), ("rna",), ("a",), ("b",), {"a": {"performance": .5}}, {"a": {"performance": .5}}, {"a": {"performance": .1}}, {"a": .5}, "a", remaining_computational_budget=1, remaining_llm_decision_budget=1)
    state.validate()
    proposal = ScientificFeedbackProposal("bad", "new_strategy", "test", (), ("scatac",), {"configuration_id": "x", "representation": "magic", "components": 8, "clusters": 3})
    result = validate_feedback_proposal(proposal, evidence=state, existing_configurations=[])
    assert not result.accepted
    assert "modality_incompatible" in result.reasons
    assert "unsupported_representation" in result.reasons


def test_gaussian_expansion_preserves_old_posterior_marginal():
    posterior = build_posterior("structured", 3)
    posterior.mean[0] = .73
    expanded = expand_posterior(posterior, n_old=3)
    np.testing.assert_allclose(expanded.mean[:9], posterior.mean)
    np.testing.assert_allclose(expanded.covariance[:9, :9], posterior.covariance)
    assert expanded.mean.shape == (12,)


def test_mixture_expansion_preserves_weights_and_old_blocks():
    posterior = build_posterior("adaptive_covariance", 3)
    expanded = expand_posterior(posterior, n_old=3)
    np.testing.assert_allclose(expanded.weights, posterior.weights)
    for old, new in zip(posterior.components, expanded.components):
        np.testing.assert_allclose(new.covariance[:9, :9], old.covariance)


def test_offline_feedback_fixture_expands_and_selects_action(tmp_path):
    result = run_offline_f5_fixture(tmp_path)
    trace = result["trace"]
    assert trace["mode"] == "offline_replay"
    assert trace["validation"]["accepted"]
    assert trace["expansion"]["affected_action_space"]
    assert trace["expansion"]["new_action_id"] == "full_cfg_new"
    assert trace["post_expansion_configuration_count"] == 4
    assert trace["selected_action"]
    assert trace["live_api_calls"] == 0


def _valid_feedback():
    return {"proposal_id":"p1","proposal_type":"none","scientific_rationale":"No additional strategy is justified.","supporting_evidence_ids":["obs:a"],"required_modalities":[],"proposed_configuration":{},"required_registered_tools":[],"scientific_assumptions":[],"expected_diagnostic_implications":{},"potential_limitations":[],"relevant_existing_configurations":["a"]}


def test_feedback_schema_rejects_analysis_plan_shape_and_missing_fields():
    with pytest.raises(FeedbackSchemaError) as error:
        parse_feedback_proposal({"plan_id":"wrong", "proposal_type":"none", "scientific_rationale":"x", "supporting_evidence_ids":[], "required_modalities":[]})
    assert "plan_id" in str(error.value)
    with pytest.raises(FeedbackSchemaError): parse_feedback_proposal({"proposal_type":"none"})
    with pytest.raises(FeedbackSchemaError): parse_feedback_proposal({**_valid_feedback(), "proposed_configuration":{"unexpected": 1}})


def test_feedback_schema_valid_no_proposal_and_dedicated_prompt():
    proposal=parse_feedback_proposal(_valid_feedback())
    assert proposal.proposal_type == "none"
    payload=_anthropic_payload({"request_type":"scientific_feedback","context":{"observed":{}},"capabilities":{}},AnthropicTransportConfig())
    assert "ScientificFeedbackProposal" in payload["system"]
    assert "feedback_schema" not in payload
    prompt=json.dumps(payload)
    assert "additionalProperties" in prompt
    assert '"plan_id":' not in prompt
    assert "scrna" in prompt and "scatac" in prompt


def test_feedback_transport_metadata_is_separated_before_strict_validation():
    raw={**_valid_feedback(), "_transport_metadata":{"model":"claude-haiku-5-5","stop_reason":"end_turn"}}
    payload, metadata=separate_feedback_transport_metadata(raw)
    proposal=parse_feedback_proposal(payload)
    assert proposal.proposal_id == "p1"
    assert metadata["stop_reason"] == "end_turn"
    with pytest.raises(FeedbackSchemaError): parse_feedback_proposal({**payload, "unexpected_scientific_field": 1})
    with pytest.raises(FeedbackSchemaError): parse_feedback_proposal({**payload, "proposed_configuration":{"unexpected": 1}})


def test_feedback_without_transport_metadata_remains_valid():
    payload, metadata=separate_feedback_transport_metadata(_valid_feedback())
    assert metadata == {}
    assert parse_feedback_proposal(payload).proposal_id == "p1"


def test_feedback_modality_aliases_are_controlled_and_preserve_provenance():
    proposal=parse_feedback_proposal({**_valid_feedback(), "required_modalities":["atac"]})
    normalized, record=normalize_feedback_modalities(proposal,available_modalities=("scrna","scatac"))
    assert normalized.required_modalities == ("scatac",)
    assert record["original_required_modalities"] == ["atac"]
    assert record["normalized_required_modalities"] == ["scatac"]
    assert record["changed"] is True
    unavailable, _=normalize_feedback_modalities(proposal,available_modalities=("scrna",))
    assert unavailable.required_modalities == ("atac",)
    unknown=parse_feedback_proposal({**_valid_feedback(), "required_modalities":["mass_spec"]})
    unknown_norm, _=normalize_feedback_modalities(unknown,available_modalities=("scrna","scatac"))
    assert unknown_norm.required_modalities == ("mass_spec",)


def test_feedback_transport_correction_retry_and_artifacts(tmp_path):
    responses=iter([{"plan_id":"bad"}, _valid_feedback()])
    transport=FeedbackTransport(mode="live",allow_live=True,live_transport=lambda request: next(responses),max_api_requests=2,correction_retries=1,artifact_dir=tmp_path)
    state=ScientificEvidenceState("cluster",{"summary_only":True},("scrna",),(),(),(),{}, {}, {}, {}, None, remaining_computational_budget=1, remaining_llm_decision_budget=1)
    proposal,metadata=transport.request(state)
    assert proposal.proposal_id == "p1"
    assert metadata["attempts"] == 2
    assert (tmp_path/"feedback_01_raw_00.json").exists()
    assert (tmp_path/"feedback_01_schema_error_00.json").exists()


def test_feedback_transport_exhaustion_and_authorization():
    with pytest.raises(ValueError): FeedbackTransport(mode="live",allow_live=False,live_transport=lambda request: _valid_feedback())
    transport=FeedbackTransport(mode="live",allow_live=True,live_transport=lambda request: {"plan_id":"bad"},max_api_requests=2,correction_retries=1)
    state=ScientificEvidenceState("cluster",{"summary_only":True},("scrna",),(),(),(),{}, {}, {}, {}, None, remaining_computational_budget=1, remaining_llm_decision_budget=1)
    with pytest.raises(FeedbackSchemaError): transport.request(state)
    assert transport.calls == 2
