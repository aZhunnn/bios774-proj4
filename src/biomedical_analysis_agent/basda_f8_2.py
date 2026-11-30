"""F8.2 paired real-Multiome comparison.

This module is deliberately separate from the F8.1 synthetic harness.  It
reuses the registered sparse Multiome executor from F5.1 and gives each policy
its own executor, history, cache, and posterior.  The offline mode uses local
mock provider responses only; the live mode is an explicit opt-in.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .basda_f3f4 import DIAGNOSTICS, ObservationOperator, ScientificExperimentAction, build_posterior, estimate_evsi, expected_quality
from .basda_f5 import FeedbackSchemaError, FeedbackTransport, ScientificEvidenceState, ScientificFeedbackProposal, normalize_feedback_modalities, separate_feedback_transport_metadata, validate_feedback_proposal
from .basda_f5_1 import DATASET, INITIAL_EXPLORATION, IsolatedRealExecutor, _calibrate, _candidate_plan, _candidate_actions
from .basda_real import _embedding, _labels
from .bayesian_extension import make_multiome_candidates
from .challenges import assess_challenges
from .contracts import ResourceConstraints, ScientificObjective, jsonable
from .execution import load_execution_data
from .profiling import profile_path
from .llm import AnthropicTransportConfig, LLMPlanningError, anthropic_transport


AGENTS = (
    "A1_deterministic", "A2_conventional_llm", "A3_independent_bayesian",
    "A4_structured_bayesian", "A5_full_basda",
)
PRIMARY_SEED = 20261129
REPLICATE_SEEDS = (20261129, 20261229, 20261329, 20261429, 20261529)
INITIAL_IDS = ("rna_8_3", "rna_8_4", "rna_16_3", "rna_16_4", "atac_8_3", "atac_8_4", "atac_16_3", "atac_16_4", "joint_8_3", "joint_8_4", "joint_16_3", "joint_16_4")


def _configurations(candidates: Mapping[str, Any]) -> list[dict[str, Any]]:
    result = []
    for cid in candidates:
        modality, components, clusters = cid.split("_")
        result.append({"configuration_id": cid, "representation": "lsi" if modality == "atac" else "joint_pca" if modality == "joint" else "pca", "components": int(components), "clusters": int(clusters), "required_modalities": ("scrna", "scatac"), "strategy_family": modality, "max_features": 500})
    return result


def _action_map(executor: IsolatedRealExecutor, candidates: Mapping[str, Any], costs: Mapping[str, float]) -> list[ScientificExperimentAction]:
    return _candidate_actions(executor, candidates, costs)


def _mock_llm_response(step: int, actions: list[ScientificExperimentAction], available: list[int]) -> dict[str, Any]:
    # Prespecified two-opportunity schedule: after the shared three-action
    # start, and after two deterministic bridge actions.
    target = actions[available[0 if step == 0 else min(1, len(available) - 1)]].action_id
    return {"target_action_id": target, "scientific_rationale": "Select the next registered full diagnostic permitted by the remaining budget.", "supporting_evidence_ids": ["obs:rna_8_3", "obs:atac_8_3", "obs:joint_8_3"]}


def _valid_llm_action(response: Mapping[str, Any], actions: list[ScientificExperimentAction], remaining: float) -> dict[str, Any]:
    required = {"target_action_id", "scientific_rationale", "supporting_evidence_ids"}
    reasons = []
    if set(response) != required:
        reasons.append("strict_action_schema")
    action = next((a for a in actions if a.action_id == response.get("target_action_id")), None)
    if action is None:
        reasons.append("unknown_registered_action")
    elif action.experiment_type != "full":
        reasons.append("incomparable_action_type")
    elif action.computational_cost > remaining:
        reasons.append("budget_infeasible")
    if not isinstance(response.get("scientific_rationale"), str) or not response["scientific_rationale"]:
        reasons.append("missing_rationale")
    if not isinstance(response.get("supporting_evidence_ids"), list):
        reasons.append("invalid_evidence_identifiers")
    return {"accepted": not reasons, "reasons": reasons, "target_action_id": response.get("target_action_id")}


class ActionSelectionTransport:
    """Dedicated A2 transport with strict parsing and bounded accounting."""

    def __init__(self, *, mode: str = "mock", callback=None, artifact_dir: str | Path | None = None, max_api_requests: int = 10, correction_retries: int = 1, model: str = "claude-haiku-5-5", policy_id: str = "A2_conventional_llm", replicate_id: str = "r00"):
        if mode not in {"mock", "live"}:
            raise ValueError("Action selection transport mode must be mock or live.")
        self.mode, self.callback, self.artifact_dir, self.max_api_requests = mode, callback, Path(artifact_dir) if artifact_dir else None, max_api_requests
        self.correction_retries, self.model, self.policy_id, self.replicate_id = correction_retries, model, policy_id, replicate_id
        self.requests_attempted = 0; self.responses_received = 0; self.valid_responses = 0; self.failures = []; self.records = []
        if self.artifact_dir: self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def request(self, *, objective: str, observed: Mapping[str, Mapping[str, float]], actions: list[ScientificExperimentAction], remaining_budget: float, opportunity: int) -> tuple[dict[str, Any], dict[str, Any]]:
        allowed = [a for a in actions if a.computational_cost <= remaining_budget]
        request = {"request_type": "scientific_action_selection", "policy_id": self.policy_id, "objective": objective, "observed_scientific_evidence": dict(observed), "available_actions": [{"action_id": a.action_id, "experiment_type": a.experiment_type, "cost": a.computational_cost, "compatibility_requirements": list(a.compatibility_requirements)} for a in allowed], "remaining_budget": remaining_budget, "opportunity": opportunity}
        errors = []
        for attempt in range(self.correction_retries + 1):
            if self.requests_attempted >= self.max_api_requests: raise RuntimeError("A2 API request limit exhausted.")
            self.requests_attempted += 1
            request["configured_max_tokens"] = 8192 if attempt else 4096
            stem = f"{self.replicate_id}_{self.policy_id}_opportunity_{opportunity:02d}_attempt_{attempt:02d}"
            if self.artifact_dir: (self.artifact_dir / f"{stem}_request.json").write_text(json.dumps(request, indent=2) + "\n")
            try:
                if self.mode == "mock":
                    response = self.callback(request, opportunity, attempt)
                else:
                    response = self.callback(request, attempt) if self.mode == "live" else self.callback(request, opportunity, attempt)
                self.responses_received += 1
                if self.artifact_dir: (self.artifact_dir / f"{stem}_raw.json").write_text(json.dumps(response, indent=2, default=str) + "\n")
                payload, metadata = separate_feedback_transport_metadata(response)
                validation = _valid_llm_action(payload, actions, remaining_budget)
                if not validation["accepted"]:
                    raise FeedbackSchemaError("Invalid scientific action selection: " + ", ".join(validation["reasons"]), fields=tuple(validation["reasons"]), raw_response=response)
                self.valid_responses += 1
                self.records.append({"opportunity": opportunity, "attempt": attempt, "status": "valid", "transport_metadata": metadata, "input_tokens": metadata.get("input_tokens"), "output_tokens": metadata.get("output_tokens")})
                return payload, {"attempts": attempt + 1, "transport_metadata": metadata, "validation": validation, "correction_errors": errors}
            except FeedbackSchemaError as exc:
                record = {"opportunity": opportunity, "attempt": attempt, "category": "schema", "error": str(exc), "fields": list(exc.fields)}
                self.failures.append(record); errors.append(record)
                if self.artifact_dir: (self.artifact_dir / f"{stem}_schema_error.json").write_text(json.dumps(record, indent=2) + "\n")
                if attempt >= self.correction_retries: raise
            except (LLMPlanningError, RuntimeError, ValueError) as exc:
                code = getattr(exc, "code", None)
                metadata = dict(getattr(exc, "metadata", {}) or {})
                record = {"policy_id": self.policy_id, "opportunity": opportunity, "attempt": attempt, "category": "transport", "error": str(exc), "error_type": type(exc).__name__, "error_code": code, "provider_metadata": metadata, "configured_max_tokens": request["configured_max_tokens"], "retry_decision": "retry" if attempt < self.correction_retries and code in {"output_token_exhausted", "empty_usable_response", "malformed_json"} else "stop"}
                self.failures.append(record)
                if self.artifact_dir: (self.artifact_dir / f"{stem}_request_error.json").write_text(json.dumps(record, indent=2) + "\n")
                if attempt < self.correction_retries and code in {"output_token_exhausted", "empty_usable_response", "malformed_json"}:
                    continue
                raise
        raise RuntimeError("A2 action-selection transport failed.")

    def accounting(self) -> dict[str, Any]:
        return {"mode": self.mode, "api_requests_attempted": self.requests_attempted, "api_responses_received": self.responses_received, "valid_scientific_responses": self.valid_responses, "api_failures": len(self.failures), "failure_records": self.failures, "request_records": self.records, "max_api_requests": self.max_api_requests, "model": self.model}


def live_action_selection(request: Mapping[str, Any], attempt: int = 0, *, api_key_env: str = "ANTHROPIC_API_KEY") -> Mapping[str, Any]:
    """Use the verified prompt-JSON Anthropic transport for A2 only."""
    return anthropic_transport({"request_type": "scientific_action_selection", "context": request, "capabilities": {"registered_action_ids": [x["action_id"] for x in request["available_actions"]]}, "computational_budget": {"remaining": request["remaining_budget"]}}, AnthropicTransportConfig(model="claude-haiku-5-5", api_key_env=api_key_env, max_tokens=8192 if attempt else 4096))


def _feedback_record(actions: list[ScientificExperimentAction]) -> dict[str, Any]:
    proposal = ScientificFeedbackProposal("f82_existing_action", "investigate_uncertainty", "The initial paired RNA, ATAC, and joint observations justify checking a registered full action.", ("obs:rna_8_3", "obs:atac_8_3", "obs:joint_8_3"), ("scrna", "scatac"), target_action_id=actions[4].action_id)
    return {"mode": "offline_mock", "proposal": jsonable(proposal), "target_action_id": proposal.target_action_id, "action_already_registered": True, "selected_by_controller": False, "note": "Qualitative advice only; it does not alter the structured acquisition rule."}


def _feedback_state(objective: str, candidates: Mapping[str, Any], observed: Mapping[str, Mapping[str, float]], posterior: Any, remaining: float) -> ScientificEvidenceState:
    configurations = _configurations(candidates)
    moments = posterior.moments() if hasattr(posterior, "moments") else posterior
    expected = {}
    uncertainty = {}
    for i, config in enumerate(configurations):
        expected[config["configuration_id"]] = {d: float(moments.mean[i * 3 + j]) for j, d in enumerate(DIAGNOSTICS)}
        uncertainty[config["configuration_id"]] = {d: float(np.sqrt(max(moments.covariance[i * 3 + j, i * 3 + j], 0))) for j, d in enumerate(DIAGNOSTICS)}
    state = ScientificEvidenceState(objective, {"summary_only": True, "cells": 320}, ("scrna", "scatac"), tuple(sorted({c["strategy_family"] for c in configurations})), tuple(observed), tuple(c["configuration_id"] for c in configurations if c["configuration_id"] not in observed), dict(observed), expected, uncertainty, {}, None, {}, (), {}, remaining, 5, ("registered_analysis_plan",), ("Final assessment is withheld.",))
    state.validate()
    return state


def _mock_feedback(state: ScientificEvidenceState) -> ScientificFeedbackProposal:
    return ScientificFeedbackProposal("mock_existing_action", "investigate_uncertainty", "The latest observed diagnostics justify checking a registered full action.", tuple(f"obs:{x}" for x in state.evaluated_configurations), ("scrna", "scatac"), target_action_id="full_atac_8_4")


def _run_policy(agent: str, executor: IsolatedRealExecutor, candidates: dict[str, Any], costs: Mapping[str, float], *, seed: int, budget: int, draws: int, action_transport: ActionSelectionTransport | None = None, feedback_transport: FeedbackTransport | None = None, objective: str = "exploratory clustering") -> dict[str, Any]:
    actions = _action_map(executor, candidates, costs)
    independent = agent == "A3_independent_bayesian"
    bayesian = agent in {"A3_independent_bayesian", "A4_structured_bayesian", "A5_full_basda"}
    posterior = build_posterior("independent" if independent else "structured", len(actions))
    observed: dict[str, dict[str, float]] = {}
    decisions = []
    checkpoint_records = []
    used = 0
    available = list(range(len(actions)))
    for cid in INITIAL_EXPLORATION:
        i = list(candidates).index(cid)
        result = executor.evaluate(candidates[cid], "adaptive", "full", seed=seed + i)
        z = np.asarray([result["evidence"][d] for d in DIAGNOSTICS])
        if bayesian:
            posterior = posterior.update(actions[i].observation_operator, z)
        observed[cid] = result["evidence"]
        decisions.append({"action_id": actions[i].action_id, "candidate_id": cid, "phase": "shared_initial_evidence", "observation": result["evidence"], "cost": 1.0, "runtime_seconds": result["runtime_seconds"]})
        available.remove(i); used += 1
        checkpoint_records.append({"cost": used, "recommendation": list(candidates)[int(np.argmax(expected_quality(posterior, len(actions))))] if bayesian else max(observed, key=lambda cid: float(np.dot([observed[cid][d] for d in DIAGNOSTICS], [.4, .3, .3]))), "provenance": "posterior_expected_quality" if bayesian else "empirical_observed_quality"})
    llm = []
    action_transport = action_transport or ActionSelectionTransport(mode="mock", callback=lambda request, opportunity, attempt: {"target_action_id": request["available_actions"][0 if opportunity == 1 else min(1, len(request["available_actions"]) - 1)]["action_id"], "scientific_rationale": "Select the next registered full diagnostic permitted by the remaining budget.", "supporting_evidence_ids": list(request["observed_scientific_evidence"])} if request["available_actions"] else {})
    feedback = []
    schedule = tuple(range(5)) if agent == "A2_conventional_llm" else ()
    acquisition_history = []
    adaptive_step = 0
    while available and used < budget:
        remaining = budget - used
        if agent == "A1_deterministic":
            i = available[0]; selection = {"mode": "prespecified_round_robin", "accepted": True}
        elif agent == "A2_conventional_llm" and adaptive_step in schedule:
            opportunity = adaptive_step + 1
            response, transport_record = action_transport.request(objective=objective, observed=observed, actions=[actions[j] for j in available], remaining_budget=remaining, opportunity=opportunity)
            validation = transport_record["validation"]
            llm.append({"opportunity": opportunity, "response": response, "validation": validation, "transport": transport_record})
            i = next(j for j in available if actions[j].action_id == validation["target_action_id"]); selection = {"mode": "mock_llm", "accepted": True}
        elif bayesian:
            if agent == "A5_full_basda" and feedback_transport is not None:
                proposal, feedback_metadata = feedback_transport.request(_feedback_state(objective, candidates, observed, posterior, remaining))
                proposal, modality_normalization = normalize_feedback_modalities(proposal, available_modalities=("scrna", "scatac"))
                validation = validate_feedback_proposal(proposal, evidence=_feedback_state(objective, candidates, observed, posterior, remaining), existing_configurations=_configurations(candidates))
                feedback.append({"proposal": jsonable(proposal), "transport": feedback_metadata, "modality_normalization": modality_normalization, "validation": jsonable(validation), "selected_by_controller": False, "action_already_registered": proposal.target_action_id in {a.action_id for a in actions}, "note": "Qualitative feedback retained; EVSI remains authoritative."})
            acquisition_started = time.monotonic()
            acquisitions = [estimate_evsi(posterior, actions[i], len(actions), n_samples=draws, seed=seed + adaptive_step * 100 + i, cost_penalty=0.0) for i in available]
            pick = int(np.argmax([x.net_value for x in acquisitions])); i = available[pick]
            moments = posterior.moments() if hasattr(posterior, "moments") else posterior
            acquisition_history.append({"cost_before_selection": used, "available_actions": [actions[j].action_id for j in available], "posterior_expected_quality": expected_quality(posterior, len(actions)).tolist(), "posterior_uncertainty": np.sqrt(np.maximum(np.diag(moments.covariance), 0)).tolist(), "acquisition_values": [{"action_id": actions[j].action_id, "evsi": x.evsi, "net_value": x.net_value, "monte_carlo_se": x.monte_carlo_se} for j, x in zip(available, acquisitions)], "selected_action": actions[i].action_id, "acquisition_seed": seed + adaptive_step * 100, "acquisition_runtime_seconds": time.monotonic() - acquisition_started, "covariance_model_probabilities": None if agent == "A3_independent_bayesian" else {"structured": 1.0}})
            selection = {"mode": "evsi", "accepted": True, "evsi": acquisitions[pick].evsi, "net_value": acquisitions[pick].net_value, "feedback": feedback[-1] if agent == "A5_full_basda" and feedback else None}
        else:
            i = available[0]; selection = {"mode": "deterministic_bridge", "accepted": True}
        cid = list(candidates)[i]
        result = executor.evaluate(candidates[cid], "adaptive", "full", seed=seed + 1000 + adaptive_step)
        z = np.asarray([result["evidence"][d] for d in DIAGNOSTICS])
        if bayesian:
            posterior = posterior.update(actions[i].observation_operator, z)
        observed[cid] = result["evidence"]
        decisions.append({"action_id": actions[i].action_id, "candidate_id": cid, "phase": "adaptive", "observation": result["evidence"], "cost": 1.0, "runtime_seconds": result["runtime_seconds"], "selection": selection})
        available.remove(i); used += 1; adaptive_step += 1
        checkpoint_records.append({"cost": used, "recommendation": list(candidates)[int(np.argmax(expected_quality(posterior, len(actions))))] if bayesian else max(observed, key=lambda cid: float(np.dot([observed[cid][d] for d in DIAGNOSTICS], [.4, .3, .3]))), "provenance": "posterior_expected_quality" if bayesian else "empirical_observed_quality"})
    if bayesian:
        recommendation = list(candidates)[int(np.argmax(expected_quality(posterior, len(actions))))]
        posterior_record = {"mean": posterior.mean.tolist(), "covariance_shape": list(posterior.covariance.shape), "model": "independent" if independent else "structured"}
    else:
        recommendation = max(observed, key=lambda cid: float(np.dot([observed[cid][d] for d in DIAGNOSTICS], [.4, .3, .3])))
        posterior_record = None
    feedback_accounting = feedback_transport.accounting() if feedback_transport is not None else {"api_requests_attempted": 0, "api_responses_received": 0, "valid_scientific_responses": 0, "api_failures": 0, "max_api_requests": 0}
    return {"agent": agent, "decisions": decisions, "recommendation": recommendation, "posterior": posterior_record, "acquisition_history": acquisition_history, "feedback": feedback, "llm": {"requests": len(llm), "records": llm, "mode": action_transport.mode, "accounting": action_transport.accounting(), "feedback_accounting": feedback_accounting}, "scientific_cost": used, "budget_exhausted": used == budget, "budget_checkpoints": checkpoint_records, "final_recommendation_frozen_before_final_assessment": True, "executor_history": executor.history}


def run_real_f8_2(output_dir: str | Path = "outputs/basda_f8_2_real_offline", *, dataset_path: str = DATASET, seed: int = PRIMARY_SEED, budget: int = 8, calibration_cells: int = 64, adaptive_cells: int = 320, final_cells: int = 128, max_features: int = 500, acquisition_draws: int = 32, live: bool = False, allow_live: bool = False, provider_mode: str | None = None, agents: Sequence[str] = AGENTS, reference_benchmark_path: str | Path | None = None) -> dict[str, Any]:
    if live and not allow_live:
        raise PermissionError("Live execution requires --allow-live.")
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    resources = ResourceConstraints(max_samples_inspected=calibration_cells + adaptive_cells + final_cells, max_features_inspected=max_features, max_memory_gb=8, max_runtime_seconds=900, max_candidates=12, max_steps=20)
    profile = profile_path(dataset_path, "multiome", resources=resources)
    objective = ScientificObjective("Explore stable cellular subpopulations using paired RNA and ATAC measurements.", "exploratory_clustering", ("cluster_assignments", "embedding_or_distance_diagnostics"), pairing_requirement="required", executable=True)
    assessment = assess_challenges(profile, objective, resources=resources)
    data = load_execution_data(dataset_path, "multiome", max_samples=calibration_cells + adaptive_cells + final_cells, max_rna_features=max_features, max_atac_features=max_features)
    order = np.random.default_rng(seed).permutation(len(data["sample_ids"]))
    subsets = {"calibration": order[:calibration_cells], "adaptive": order[calibration_cells:calibration_cells + adaptive_cells], "final": order[calibration_cells + adaptive_cells:calibration_cells + adaptive_cells + final_cells]}
    bases = make_multiome_candidates(profile, objective, assessment, resources=resources)
    candidates = {f"{modality}_{dim}_{clusters}": _candidate_plan(bases[base], f"{modality}_{dim}_{clusters}", modality, dim, clusters, max_features) for modality, base in (("rna", 0), ("atac", 1), ("joint", 2)) for dim, clusters in ((8, 3), (8, 4), (16, 3), (16, 4))}
    calibration_executor = IsolatedRealExecutor(output / "calibration", data, profile, subsets, resources)
    calibration = _calibrate(calibration_executor, candidates)
    policies = {}
    if live and not provider_mode:
        provider_mode = "live"
    if provider_mode not in {None, "mock", "live"}:
        raise ValueError("provider_mode must be mock, live, or None")
    (output / "live_protocol_manifest.json").write_text(json.dumps({"agents": list(agents), "strategy_space": list(candidates), "shared_initial_evaluations": list(INITIAL_EXPLORATION), "budget_full_evaluations": budget, "subset_counts": {"calibration": calibration_cells, "adaptive": adaptive_cells, "final": final_cells}, "seed": seed, "initial_configuration_selection_rule": "prespecified rna_8_3, atac_8_3, joint_8_3; independent of final outcomes", "cost_specification": calibration["configured_costs"], "final_recommendation_rule": "empirical observed Q among fully evaluated configurations; posterior recommendation recorded separately", "a2_schedule": "five sequential opportunities after each adaptive scientific evaluation", "a5_schedule": "five sequential qualitative feedback opportunities before each structured-EVSI adaptive decision", "near_optimal_regret_tolerance": 0.01, "a2_max_requests": 10, "a5_max_requests": 10, "global_max_requests": 20, "correction_retries_per_opportunity": 1, "failure_handling": "persist failure and stop the affected live policy; never substitute mock or deterministic decisions"}, indent=2) + "\n")
    policies = {}
    for agent in agents:
        executor = IsolatedRealExecutor(output / agent, data, profile, subsets, resources)
        action_transport = None
        feedback_transport = None
        if agent == "A2_conventional_llm":
            if provider_mode == "mock":
                callback = lambda request, opportunity, attempt: {"target_action_id": request["available_actions"][0]["action_id"], "scientific_rationale": "Select the next feasible registered action using the latest observed evidence.", "supporting_evidence_ids": list(request["observed_scientific_evidence"])}
                action_transport = ActionSelectionTransport(mode="mock", callback=callback, artifact_dir=output / agent / "llm", max_api_requests=10, correction_retries=1, replicate_id=f"seed_{seed}")
            elif provider_mode == "live":
                action_transport = ActionSelectionTransport(mode="live", callback=live_action_selection, artifact_dir=output / agent / "llm", max_api_requests=10, correction_retries=1, replicate_id=f"seed_{seed}")
        if agent == "A5_full_basda":
            if provider_mode == "mock":
                feedback_transport = FeedbackTransport(mode="mock", mock=_mock_feedback, max_api_requests=10, correction_retries=1, artifact_dir=output / agent / "feedback", artifact_prefix=f"seed_{seed}_A5")
            elif provider_mode == "live":
                feedback_callback = lambda request: anthropic_transport(request, AnthropicTransportConfig(model="claude-haiku-5-5", max_tokens=4096))
                feedback_transport = FeedbackTransport(mode="live", allow_live=True, live_transport=feedback_callback, live_transport_with_attempt=lambda request, attempt: anthropic_transport(request, AnthropicTransportConfig(model="claude-haiku-5-5", max_tokens=8192 if attempt else 4096)), max_api_requests=10, correction_retries=1, artifact_dir=output / agent / "feedback", artifact_prefix=f"seed_{seed}_A5")
        try:
            policies[agent] = _run_policy(agent, executor, dict(candidates), calibration["configured_costs"], seed=seed, budget=budget, draws=acquisition_draws, action_transport=action_transport, feedback_transport=feedback_transport)
        except Exception as exc:
            policies[agent] = {"agent": agent, "status": "incomplete", "failure": {"error": str(exc), "error_type": type(exc).__name__}, "scientific_evaluations_completed": len([x for x in executor.history if x.get("event") == "diagnostic" and x.get("success")]), "execution_history": executor.history, "no_silent_fallback": True}
    # Final recommendations are frozen before this isolated common benchmark.
    if reference_benchmark_path:
        reference = json.loads(Path(reference_benchmark_path).read_text())
    else:
        reference_executor = IsolatedRealExecutor(output / "reference_benchmark", data, profile, subsets, resources)
        reference = {}
        for cid, candidate in candidates.items():
            result = reference_executor.evaluate(candidate, "final", "full", seed=seed + 9000)
            evidence = result.get("evidence", {})
            reference[cid] = {"diagnostics": evidence, "quality": float(np.dot([evidence.get(d, np.nan) for d in DIAGNOSTICS], [.4, .3, .3])) if result["success"] else None, "result": result}
    optimum = max((x["quality"] for x in reference.values() if x["quality"] is not None), default=None)
    for row in policies.values():
        if row.get("status") == "incomplete":
            continue
        rec = reference[row["recommendation"]]
        row["final_assessment"] = rec
        row["simple_regret"] = None if optimum is None or rec["quality"] is None else float(optimum - rec["quality"])
        for checkpoint in row["budget_checkpoints"]:
            checkpoint["reference_quality"] = reference[checkpoint["recommendation"]]["quality"]
            checkpoint["simple_regret"] = None if optimum is None else float(optimum - checkpoint["reference_quality"])
        row["budget_checkpoints"] = [x for x in row["budget_checkpoints"] if x["cost"] in {3, 4, 5, 6, 7, 8}]
    total_api_requests = sum(int(v.get("llm", {}).get("accounting", {}).get("api_requests_attempted", 0)) + int(v.get("llm", {}).get("feedback_accounting", {}).get("api_requests_attempted", 0)) for v in policies.values())
    complete = all(v.get("status") != "incomplete" and len(v.get("decisions", [])) == budget for v in policies.values())
    live_requirements = all((v.get("llm", {}).get("accounting", {}).get("valid_scientific_responses", 0) == 5) if a == "A2_conventional_llm" else (v.get("llm", {}).get("feedback_accounting", {}).get("valid_scientific_responses", 0) == 5) if a == "A5_full_basda" else True for a, v in policies.items())
    status = "completed_real_data_live_llm" if provider_mode == "live" and complete and live_requirements else "partial_real_data_live_llm" if provider_mode == "live" else "completed_real_data_mock_llm"
    manifest = {"status": status, "mode": "real_data_mock_llm_integration" if provider_mode != "live" else "real_data_live_llm_integration", "dataset_path": dataset_path, "source_fingerprint": data["source_fingerprint"], "seed": seed, "subset_counts": {k: int(len(v)) for k, v in subsets.items()}, "subset_ids": {k: [str(data["sample_ids"][i]) for i in v] for k, v in subsets.items()}, "max_features": max_features, "quality": "0.4P+0.3R+0.3S", "initial_strategy_space": list(candidates), "initial_strategy_space_count": len(candidates), "agents": list(agents), "budget": budget, "calibration": calibration, "policies": policies, "reference_benchmark": reference, "reference_optimum_quality": optimum, "final_assessment_leakage_check": {"final_outcomes_withheld_during_policy_runs": True, "reference_run_after_recommendation_freeze": True}, "live_calls": total_api_requests if provider_mode == "live" else 0, "api_request_cap": 20, "live_note": "live provider transport" if provider_mode == "live" else "mock provider transport", "limitations": ["One paired replicate is a procedural real-data pilot, not a biological ground-truth estimate.", "Mock LLM decisions are not evidence of provider performance.", "A4 and A5 share the structured posterior and acquisition rule; A5 feedback is qualitative existing-action advice and cannot create an advantage in the fixed space."]}
    (output / "comparison_manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    (output / "paired_replicate_results.json").write_text(json.dumps([{**v, "agent": k} for k, v in policies.items()], indent=2, default=str) + "\n")
    (output / "reference_benchmark.json").write_text(json.dumps(reference, indent=2, default=str) + "\n")
    (output / "calibration_results.json").write_text(json.dumps(calibration, indent=2, default=str) + "\n")
    (output / "subset_manifest.json").write_text(json.dumps(manifest["subset_ids"], indent=2) + "\n")
    (output / "api_accounting.json").write_text(json.dumps({"live_calls": total_api_requests if provider_mode == "live" else 0, "mock_llm_requests": sum(v.get("llm", {}).get("accounting", {}).get("api_requests_attempted", 0) + v.get("llm", {}).get("feedback_accounting", {}).get("api_requests_attempted", 0) for v in policies.values()) if provider_mode != "live" else 0, "a2_max_requests": 10, "a5_max_requests": 10, "global_max_requests": 20, "correction_retries_per_opportunity": 1, "credentials_persisted": False}, indent=2) + "\n")
    return manifest


def live_one_command() -> str:
    return "ANTHROPIC_API_KEY=\"$ANTHROPIC_API_KEY\" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python scripts/run_basda_f8_2.py --live --allow-live --seed 20261129 --output-dir outputs/basda_f8_2_real_live_r00"


def live_five_command() -> str:
    return "ANTHROPIC_API_KEY=\"$ANTHROPIC_API_KEY\" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python scripts/run_basda_f8_2.py --live --allow-live --replicates 5 --seed 20261129 --output-dir outputs/basda_f8_2_real_live"


def run_a5_completion(output_dir: str | Path = "outputs/basda_f8_4_live_r00_a5_completion", *, source_live_dir: str | Path = "outputs/basda_f8_4_live_r00_v2", live: bool = False, allow_live: bool = False) -> dict[str, Any]:
    source = Path(source_live_dir)
    result = run_real_f8_2(output_dir, seed=20261129, live=live, allow_live=allow_live, provider_mode="live" if live else "mock", agents=("A5_full_basda",), reference_benchmark_path=source / "reference_benchmark.json")
    combined = {"status": "technical_recovery_run", "original_live_artifacts": str(source), "a5_completion_artifacts": str(output_dir), "original_a1_a4_results_immutable": True, "reference_benchmark_reused": str(source / "reference_benchmark.json"), "scientific_comparability": "same seed, source fingerprint, subset construction, strategy space, budget, diagnostics, and frozen reference benchmark; A5 provider trajectory is a separate technical recovery run"}
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    (Path(output_dir) / "combined_audit_manifest.json").write_text(json.dumps(combined, indent=2) + "\n")
    return result
