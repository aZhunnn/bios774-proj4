import json
import os
import subprocess
import sys

import biomedical_analysis_agent.basda_f8_2 as f82
from biomedical_analysis_agent.basda_f8_2 import AGENTS, ActionSelectionTransport, live_five_command, live_one_command, run_real_f8_2
from biomedical_analysis_agent.basda_f3f4 import ScientificExperimentAction, DIAGNOSTICS
from biomedical_analysis_agent.basda_f5 import FeedbackTransport, ScientificEvidenceState, ScientificFeedbackProposal
from biomedical_analysis_agent.llm import LLMPlanningError


def test_f82_commands_are_explicitly_bounded():
    assert "--live --allow-live" in live_one_command()
    assert "--live --allow-live" in live_five_command()
    assert "--replicates 5" in live_five_command()


def test_f82_real_offline_pilot(tmp_path):
    manifest = run_real_f8_2(tmp_path, acquisition_draws=4)
    assert manifest["status"] == "completed_real_data_mock_llm"
    assert manifest["subset_counts"] == {"calibration": 64, "adaptive": 320, "final": 128}
    assert manifest["agents"] == list(AGENTS)
    assert manifest["live_calls"] == 0
    assert manifest["final_assessment_leakage_check"]["final_outcomes_withheld_during_policy_runs"]
    assert manifest["final_assessment_leakage_check"]["reference_run_after_recommendation_freeze"]
    assert manifest["policies"]["A2_conventional_llm"]["llm"]["requests"] == 5
    assert all(item["action_already_registered"] for item in manifest["policies"]["A5_full_basda"]["feedback"])
    assert all(item["selected_by_controller"] is False for item in manifest["policies"]["A5_full_basda"]["feedback"])
    assert all(v["scientific_cost"] == 8 for v in manifest["policies"].values())
    assert all(v["final_assessment"]["result"]["success"] for v in manifest["policies"].values())
    saved = json.loads((tmp_path / "comparison_manifest.json").read_text())
    assert saved["source_fingerprint"] == manifest["source_fingerprint"]
    assert all([3, 4, 5, 6, 7, 8] == [x["cost"] for x in v["budget_checkpoints"]] for v in manifest["policies"].values())


def test_a2_transport_is_sequential_and_strict(tmp_path):
    action = ScientificExperimentAction("full_a", "strategy_a", "full", DIAGNOSTICS, None, 1.0, {}, ("registered",), {}, "callback")
    calls = []
    transport = ActionSelectionTransport(mode="mock", artifact_dir=tmp_path, callback=lambda request, opportunity, attempt: (calls.append(dict(request["observed_scientific_evidence"])) or {"target_action_id": "full_a", "scientific_rationale": "Use the registered action.", "supporting_evidence_ids": list(request["observed_scientific_evidence"]) }))
    response, record = transport.request(objective="objective", observed={"rna_8_3": {"performance": .7}}, actions=[action], remaining_budget=1, opportunity=1)
    assert response["target_action_id"] == "full_a"
    assert record["validation"]["accepted"]
    assert calls == [{"rna_8_3": {"performance": .7}}]
    assert transport.accounting()["api_requests_attempted"] == 1
    assert len(list(tmp_path.glob("*_raw.json"))) == 1


def test_cli_live_path_with_injected_provider(tmp_path):
    env = dict(os.environ, PYTHONPATH="src", PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([sys.executable, "scripts/run_basda_f8_2.py", "--live", "--allow-live", "--mock-provider", "--seed", "20261129", "--output-dir", str(tmp_path)], cwd=".", env=env, capture_output=True, text=True, check=True)
    payload = json.loads(result.stdout)
    assert payload["status"] == "completed_real_data_mock_llm"
    manifest = json.loads((tmp_path / "comparison_manifest.json").read_text())
    assert manifest["live_calls"] == 0
    assert manifest["policies"]["A2_conventional_llm"]["llm"]["accounting"]["api_requests_attempted"] == 5
    assert manifest["policies"]["A5_full_basda"]["llm"]["feedback_accounting"]["api_requests_attempted"] == 5
    assert manifest["api_request_cap"] == 20


def test_a2_output_exhaustion_retries_with_increased_tokens(tmp_path):
    action = ScientificExperimentAction("full_a", "strategy_a", "full", DIAGNOSTICS, None, 1.0, {}, ("registered",), {}, "callback")
    attempts = []
    def provider(request, attempt):
        attempts.append(request["configured_max_tokens"])
        if attempt == 0:
            raise LLMPlanningError("exhausted", code="output_token_exhausted", metadata={"stop_reason": "max_tokens", "output_tokens": 4096})
        return {"target_action_id": "full_a", "scientific_rationale": "Use the registered action.", "supporting_evidence_ids": []}
    transport = ActionSelectionTransport(mode="live", callback=provider, artifact_dir=tmp_path, max_api_requests=2, correction_retries=1)
    response, _ = transport.request(objective="objective", observed={}, actions=[action], remaining_budget=1, opportunity=1)
    assert response["target_action_id"] == "full_a"
    assert attempts == [4096, 8192]
    assert transport.accounting()["api_requests_attempted"] == 2
    assert "output_token_exhausted" in next(tmp_path.glob("*_request_error.json")).read_text()


def test_a5_output_exhaustion_retries_and_counts():
    state = ScientificEvidenceState("objective", {}, ("scrna", "scatac"), ("rna",), ("rna_8_3",), (), {"rna_8_3": {"performance": .5}}, {}, {}, {}, None, remaining_computational_budget=1, remaining_llm_decision_budget=1)
    calls = []
    proposal = {"proposal_id": "p", "proposal_type": "none", "scientific_rationale": "No change.", "supporting_evidence_ids": [], "required_modalities": ["scrna", "scatac"]}
    def provider(request):
        calls.append(1)
        if len(calls) == 1:
            raise LLMPlanningError("exhausted", code="output_token_exhausted", metadata={"stop_reason": "max_tokens"})
        return proposal
    transport = FeedbackTransport(mode="live", allow_live=True, live_transport=provider, max_api_requests=2, correction_retries=1)
    result, _ = transport.request(state)
    assert result.proposal_id == "p"
    assert transport.accounting()["api_requests_attempted"] == 2


def test_production_transport_factory_wires_a2_and_a5(monkeypatch, tmp_path):
    calls = []
    def provider(request, config):
        calls.append(request["request_type"])
        if request["request_type"] == "scientific_action_selection":
            action = request["capabilities"]["registered_action_ids"][0]
            return {"target_action_id": action, "scientific_rationale": "Registered action is feasible.", "supporting_evidence_ids": list(request["context"]["observed_scientific_evidence"])}
        return {"proposal_id": "p", "proposal_type": "investigate_uncertainty", "scientific_rationale": "Review the latest registered evidence.", "supporting_evidence_ids": [], "required_modalities": ["scrna", "scatac"], "target_action_id": "full_atac_8_4"}
    monkeypatch.setattr(f82, "anthropic_transport", provider)
    manifest = run_real_f8_2(tmp_path, live=True, allow_live=True, provider_mode="live", acquisition_draws=2)
    assert manifest["status"] == "completed_real_data_live_llm"
    assert calls.count("scientific_action_selection") == 5
    assert calls.count("scientific_feedback") == 5
    a2 = list((tmp_path / "A2_conventional_llm" / "llm").glob("*_raw.json"))
    a5 = list((tmp_path / "A5_full_basda" / "feedback").glob("*_raw.json"))
    assert len(a2) == 5 and len({p.name for p in a2}) == 5
    assert len(a5) == 5 and len({p.name for p in a5}) == 5
