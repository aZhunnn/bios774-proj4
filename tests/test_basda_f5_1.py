import numpy as np
import pytest
import json

from biomedical_analysis_agent.basda_f5 import ScientificEvidenceState, normalize_feedback_modalities, parse_feedback_proposal, separate_feedback_transport_metadata, validate_feedback_proposal
from biomedical_analysis_agent.basda_f5_1 import DATASET, run_f51_offline


def _valid_live_feedback(request):
    return {"proposal_id":"mock-live-1","proposal_type":"none","scientific_rationale":"No additional strategy is justified by the bounded evidence.","supporting_evidence_ids":[],"required_modalities":[],"proposed_configuration":{},"required_registered_tools":[],"scientific_assumptions":[],"expected_diagnostic_implications":{},"potential_limitations":[],"relevant_existing_configurations":[]}


@pytest.mark.skipif(not __import__("pathlib").Path(DATASET).exists(), reason="real Multiome source is not mounted")
def test_f51_real_offline_feedback_isolated_and_complete(tmp_path):
    result=run_f51_offline(tmp_path,adaptive_cells=64,calibration_cells=40,final_cells=40,max_features=80,acquisition_draws=32,budget_actions=3)
    assert result["live_api_calls"] == 0
    assert result["subset_counts"] == {"calibration":40,"adaptive":64,"final":40}
    assert result["calibration"]["rows"]
    for policy in result["policies"].values():
        assert policy["initial_exploration"] == ["rna_8_3","atac_8_3","joint_8_3"]
        assert policy["final_assessment"]["success"]
        assert set(policy["final_assessment"]["evidence"]) == {"performance","robustness","stability"}
        assert policy["final_assessment"]["feedback_to_controller"] is False
    assert result["policies"]["offline_llm_replay"]["feedback"][0]["validation"]["accepted"]
    assert any(d["candidate_id"] == "atac_32_3" for d in result["policies"]["offline_llm_replay"]["decisions"] + [{"candidate_id":result["policies"]["offline_llm_replay"]["recommendation"]}]) or result["policies"]["offline_llm_replay"]["recommendation"] != ""


@pytest.mark.skipif(not __import__("pathlib").Path(DATASET).exists(), reason="real Multiome source is not mounted")
def test_f51_live_controller_accounts_mocked_response_end_to_end(tmp_path):
    result=run_f51_offline(tmp_path,adaptive_cells=32,calibration_cells=20,final_cells=20,max_features=40,acquisition_draws=8,budget_actions=3,feedback_mode_override="live",max_feedback_calls=1,max_api_requests=1,live_transport_override=_valid_live_feedback)
    assert result["status"] == "completed_live_feedback"
    assert result["live_api_calls"] == 1
    assert result["api_requests_attempted"] == 1
    assert result["api_responses_received"] == 1
    assert result["valid_scientific_responses"] == 1
    live=result["policies"]["live_llm_expanded"]
    assert live["feedback_trigger_reached"] is True
    assert live["api_accounting"]["api_requests_attempted"] == 1
    assert (tmp_path/"live_llm_expanded"/"feedback"/"feedback_01_raw_00.json").exists()


@pytest.mark.skipif(not __import__("pathlib").Path(DATASET).exists(), reason="real Multiome source is not mounted")
def test_f51_live_controller_reports_provider_failure_and_zero_is_not_success(tmp_path):
    def fail(_request):
        raise RuntimeError("mock provider unavailable")
    result=run_f51_offline(tmp_path,adaptive_cells=32,calibration_cells=20,final_cells=20,max_features=40,acquisition_draws=8,budget_actions=3,feedback_mode_override="live",max_feedback_calls=1,max_api_requests=1,live_transport_override=fail)
    assert result["status"] == "completed_live_feedback_with_failures"
    assert result["live_api_calls"] == 1
    assert result["api_responses_received"] == 0
    assert result["valid_scientific_responses"] == 0
    assert result["api_failures"] == 1
    assert result["policies"]["live_llm_expanded"]["feedback"][0]["status"] == "failed"


@pytest.mark.skipif(not __import__("pathlib").Path(DATASET).exists(), reason="real Multiome source is not mounted")
def test_f51_rejects_budget_below_initial_exploration(tmp_path):
    with pytest.raises(ValueError, match="insufficient for the initial exploration"):
        run_f51_offline(tmp_path,adaptive_cells=32,calibration_cells=20,final_cells=20,max_features=40,acquisition_draws=8,budget_actions=2,feedback_mode_override="live",live_transport_override=_valid_live_feedback)


def test_f51_replays_recorded_live_v4_responses_without_api_call():
    root=__import__("pathlib").Path("outputs/basda_f5_1_live_v4/live_llm_expanded/feedback")
    if not root.exists(): pytest.skip("recorded live_v4 artifacts are not present")
    request=json.loads((root/"feedback_01_request_00.json").read_text())
    context=request["context"]
    state=ScientificEvidenceState(context["scientific_objective"],context["dataset_characteristics"],tuple(context["available_modalities"]),tuple(context["strategy_families"]),tuple(context["evaluated_configurations"]),tuple(context["unevaluated_configurations"]),context["observed_diagnostics"],context["posterior_expected_diagnostics"],context["posterior_uncertainty"],context["posterior_expected_quality"],context["recommended_strategy"],context["covariance_model_probabilities"],tuple(context["failures"]),context["artifact_availability"],context["remaining_computational_budget"],context["remaining_llm_decision_budget"],tuple(context["registered_tools"]),tuple(context["assumptions_limitations"]))
    existing=[{"configuration_id":cid,"required_modalities":tuple(context["available_modalities"])} for cid in context["evaluated_configurations"]]
    for filename in ("feedback_01_raw_00.json","feedback_01_raw_01.json"):
        raw=json.loads((root/filename).read_text())
        payload, metadata=separate_feedback_transport_metadata(raw)
        proposal=parse_feedback_proposal(payload)
        normalized, normalization=normalize_feedback_modalities(proposal,available_modalities=state.available_modalities)
        validation=validate_feedback_proposal(normalized,evidence=state,existing_configurations=existing)
        assert metadata["stop_reason"] == "end_turn"
        assert proposal.proposal_type == "investigate_uncertainty"
        assert normalization["changed"] is ("atac" in proposal.required_modalities)
        assert validation.accepted is True
        assert proposal.proposed_configuration == {}


@pytest.mark.skipif(not __import__("pathlib").Path(DATASET).exists(), reason="real Multiome source is not mounted")
def test_f51_controller_replays_recorded_live_v4_response_end_to_end(tmp_path):
    fixture=__import__("pathlib").Path("outputs/basda_f5_1_live_v4/live_llm_expanded/feedback/feedback_01_raw_00.json")
    if not fixture.exists(): pytest.skip("recorded live_v4 response is not present")
    response=json.loads(fixture.read_text())
    result=run_f51_offline(tmp_path,adaptive_cells=32,calibration_cells=20,final_cells=20,max_features=40,acquisition_draws=8,budget_actions=3,feedback_mode_override="live",max_feedback_calls=1,max_api_requests=1,live_transport_override=lambda request: response)
    live=result["policies"]["live_llm_expanded"]
    assert result["status"] == "completed_live_feedback"
    assert result["valid_scientific_responses"] == 1
    assert live["feedback"][0]["validation"]["accepted"] is True
    assert live["feedback"][0]["proposal"]["proposal_type"] == "investigate_uncertainty"
    assert live["new_configurations_introduced"] == 0
    assert len(live["posterior_expected_quality"]) == 12


@pytest.mark.skipif(not __import__("pathlib").Path("outputs/basda_f5_1_live_v5/live_llm_expanded/feedback/feedback_01_raw_00.json").exists(), reason="recorded live_v5 response is not present")
def test_f51_replays_actual_live_v5_alias_and_does_not_expand(tmp_path):
    fixture=__import__("pathlib").Path("outputs/basda_f5_1_live_v5/live_llm_expanded/feedback/feedback_01_raw_00.json")
    response=json.loads(fixture.read_text())
    result=run_f51_offline(tmp_path,adaptive_cells=32,calibration_cells=20,final_cells=20,max_features=40,acquisition_draws=8,budget_actions=3,feedback_mode_override="live",max_feedback_calls=1,max_api_requests=1,live_transport_override=lambda request: response)
    live=result["policies"]["live_llm_expanded"]
    assert live["feedback"][0]["original_proposal"]["required_modalities"] == ["atac"]
    assert live["feedback"][0]["proposal"]["required_modalities"] == ["scatac"]
    assert live["feedback"][0]["validation"]["accepted"] is True
    assert live["new_configurations_introduced"] == 0
    assert result["live_api_calls"] == 1
