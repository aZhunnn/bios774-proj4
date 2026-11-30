"""Replay the recorded F5.1 live feedback response through F6.1 validation."""
from __future__ import annotations

import json
from pathlib import Path

from biomedical_analysis_agent.basda_f5 import (
    ScientificEvidenceState,
    normalize_feedback_modalities,
    parse_feedback_proposal,
    separate_feedback_transport_metadata,
    validate_feedback_proposal,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/basda_f5_1_live_v5/live_llm_expanded/feedback"
OUT = ROOT / "outputs/basda_f6_1_replay"


def main() -> None:
    request=json.loads((SOURCE/"feedback_01_request_00.json").read_text())
    raw=json.loads((SOURCE/"feedback_01_raw_00.json").read_text())
    context=request["context"]
    state=ScientificEvidenceState(
        context["scientific_objective"], context["dataset_characteristics"], tuple(context["available_modalities"]),
        tuple(context["strategy_families"]), tuple(context["evaluated_configurations"]), tuple(context["unevaluated_configurations"]),
        context["observed_diagnostics"], context["posterior_expected_diagnostics"], context["posterior_uncertainty"],
        context["posterior_expected_quality"], context["recommended_strategy"], context["covariance_model_probabilities"],
        tuple(context["failures"]), context["artifact_availability"], context["remaining_computational_budget"],
        context["remaining_llm_decision_budget"], tuple(context["registered_tools"]), tuple(context["assumptions_limitations"]),
    )
    state.validate()
    scientific_payload, transport_metadata=separate_feedback_transport_metadata(raw)
    original=parse_feedback_proposal(scientific_payload)
    normalized, modality_normalization=normalize_feedback_modalities(original,available_modalities=state.available_modalities)
    existing=[{"configuration_id":cid,"required_modalities":tuple(state.available_modalities)} for cid in context["evaluated_configurations"]]
    validation=validate_feedback_proposal(normalized,evidence=state,existing_configurations=existing)
    available_actions=list(context["evaluated_configurations"])+list(context["unevaluated_configurations"])
    referenced_action="atac_8_4" if "atac_8_4" in available_actions else None
    result={
        "replay_only": True,
        "fresh_live_api_calls": 0,
        "source_artifacts":[str(SOURCE/"feedback_01_request_00.json"),str(SOURCE/"feedback_01_raw_00.json")],
        "transport_metadata":transport_metadata,
        "original_proposal":{
            "proposal_id":original.proposal_id,"proposal_type":original.proposal_type,
            "required_modalities":list(original.required_modalities),"proposed_configuration":dict(original.proposed_configuration),
            "supporting_evidence_ids":list(original.supporting_evidence_ids),"required_registered_tools":list(original.required_registered_tools),
            "scientific_rationale":original.scientific_rationale,
        },
        "normalized_proposal":{
            "proposal_id":normalized.proposal_id,"proposal_type":normalized.proposal_type,
            "required_modalities":list(normalized.required_modalities),"proposed_configuration":dict(normalized.proposed_configuration),
            "supporting_evidence_ids":list(normalized.supporting_evidence_ids),"required_registered_tools":list(normalized.required_registered_tools),
            "scientific_rationale":normalized.scientific_rationale,
        },
        "modality_normalization":modality_normalization,
        "schema_validation":{"valid":True,"transport_metadata_removed_before_validation":True},
        "scientific_compatibility_validation":{
            "accepted":validation.accepted,"reasons":list(validation.reasons),"executable_configuration":dict(validation.executable_configuration),
        },
        "action_registry_audit":{
            "available_action_ids":available_actions,"existing_neighbor_atac_8_4_available":referenced_action is not None,
            "executable_action_identified":False,
            "reason":"The proposal contract has no target_action_id and its proposed_configuration is empty; the target is discussed in rationale but cannot be bound to an executable action without inference.",
        },
        "strategy_space_changed":False,"posterior_expansion_necessary":False,"bayesian_acquisition_selected_action":False,
        "interpretation":"The corrected proposal is an accepted existing-space uncertainty investigation after alias normalization, but it contributes qualitative scientific reasoning rather than a bound executable action or new strategy.",
    }
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"recorded_live_v5_replay.json").write_text(json.dumps(result,indent=2)+"\n")
    (OUT/"README.md").write_text("# F6.1 recorded live_v5 replay\n\nThis directory contains replay of the saved provider response and original evidence state. It is not a new live experiment; `fresh_live_api_calls` is zero.\n")


if __name__ == "__main__":
    main()
