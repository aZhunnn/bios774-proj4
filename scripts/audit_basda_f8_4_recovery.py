"""Create a non-destructive audit of the F8.4 first-replicate recovery.

This script reads only saved artifacts.  It never invokes the scientific
evaluator or an LLM transport and writes only a new combined-audit directory.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "outputs/basda_f8_4_live_r00_v2"
RECOVERY = ROOT / "outputs/basda_f8_4_live_r00_a5_completion"
OUT = ROOT / "outputs/basda_f8_4_combined"


def read(path: Path):
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def policy_results(path: Path):
    value = read(path / "paired_replicate_results.json")
    return value if isinstance(value, list) else [value]


def feedback_accounting(policy):
    llm = policy.get("llm") or {}
    return llm.get("feedback_accounting") or llm.get("accounting") or {}


def provider_accounting(policy):
    llm = policy.get("llm") or {}
    return llm.get("accounting") or {}


def feedback_audit(policy):
    rows = []
    for index, record in enumerate(policy.get("feedback") or [], 1):
        proposal = record.get("proposal") or record.get("response") or {}
        transport = record.get("transport") or {}
        metadata = transport.get("transport_metadata") or {}
        validation = record.get("validation") or {}
        rows.append(
            {
                "opportunity": index,
                "scientific_evidence_ids": proposal.get("supporting_evidence_ids", []),
                "scientific_rationale": proposal.get("scientific_rationale"),
                "proposal_type": proposal.get("proposal_type"),
                "proposed_configuration": proposal.get("proposed_configuration", {}),
                "target_action_id": proposal.get("target_action_id"),
                "validation": validation,
                "actual_evsi_selected_action": None,
                "selected_by_controller": bool(record.get("selected_by_controller")),
                "transport": {
                    "model": metadata.get("model"),
                    "stop_reason": metadata.get("stop_reason"),
                    "input_tokens": metadata.get("input_tokens"),
                    "output_tokens": metadata.get("output_tokens"),
                    "status": transport.get("request_status"),
                },
            }
        )
    for row, decision in zip(rows, [d for d in policy.get("decisions", []) if d.get("phase") == "adaptive"]):
        row["actual_evsi_selected_action"] = decision.get("candidate_id")
    return rows


def summarize_policy(agent, policy, reference):
    checkpoints = policy.get("budget_checkpoints") or []
    regrets = [c.get("simple_regret") for c in checkpoints if c.get("simple_regret") is not None]
    near = [c for c in checkpoints if c.get("simple_regret") is not None and c["simple_regret"] <= 0.01]
    optimum = [c for c in checkpoints if c.get("simple_regret") == 0.0]
    decisions = [d.get("candidate_id") for d in policy.get("decisions", [])]
    accounting = provider_accounting(policy)
    fb_accounting = feedback_accounting(policy)
    records = policy.get("feedback") or []
    metadata = [
        (r.get("transport") or {}).get("transport_metadata") or {} for r in records
    ]
    metadata.extend(
        (r.get("transport") or {}).get("transport_metadata") or {}
        for r in (policy.get("llm") or {}).get("records", [])
    )
    llm_latency = [
        (r.get("transport") or {}).get("runtime_seconds")
        for r in records
        if (r.get("transport") or {}).get("runtime_seconds") is not None
    ]
    return {
        "agent": agent,
        "action_sequence": decisions,
        "recommendation_sequence_costs_3_to_8": [
            {"cost": c.get("cost"), "recommendation": c.get("recommendation")}
            for c in checkpoints
        ],
        "reference_quality_sequence_costs_3_to_8": [
            {"cost": c.get("cost"), "quality": c.get("reference_quality")}
            for c in checkpoints
        ],
        "simple_regret_sequence_costs_3_to_8": [
            {"cost": c.get("cost"), "simple_regret": c.get("simple_regret")}
            for c in checkpoints
        ],
        "mean_regret_costs_4_to_8": mean(regrets[1:]) if len(regrets) >= 6 else None,
        "final_regret": policy.get("simple_regret"),
        "first_optimal_recommendation_cost": optimum[0].get("cost") if optimum else None,
        "first_near_optimal_recommendation_cost": near[0].get("cost") if near else None,
        "scientific_runtime_seconds": sum(
            float(d.get("runtime_seconds", 0.0)) for d in policy.get("decisions", [])
        ) if policy.get("decisions") else None,
        "bayesian_acquisition_runtime_seconds": sum(
            float(a.get("acquisition_runtime_seconds", 0.0))
            for a in policy.get("acquisition_history", [])
        ) if policy.get("acquisition_history") else None,
        "llm_latency_seconds": sum(llm_latency) if llm_latency else None,
        "input_tokens": sum(m.get("input_tokens", 0) or 0 for m in metadata) or None,
        "output_tokens": sum(m.get("output_tokens", 0) or 0 for m in metadata) or None,
        "api_requests": accounting.get("api_requests_attempted", 0) + fb_accounting.get("api_requests_attempted", 0),
        "api_responses": accounting.get("api_responses_received", 0) + fb_accounting.get("api_responses_received", 0),
        "provider_validation_failures": accounting.get("api_failures", 0) + fb_accounting.get("api_failures", 0),
        "scientific_feedback_compatibility_rejections": sum(
            not bool((r.get("validation") or {}).get("accepted")) for r in records
        ),
        "final_recommendation_frozen_before_final_assessment": policy.get(
            "final_recommendation_frozen_before_final_assessment"
        ),
        "feedback_count": len(records),
        "feedback_audit": feedback_audit(policy),
        "reference_optimum": reference,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    original_manifest = read(ORIGINAL / "comparison_manifest.json")
    recovery_manifest = read(RECOVERY / "comparison_manifest.json")
    original_protocol = read(ORIGINAL / "live_protocol_manifest.json")
    recovery_protocol = read(RECOVERY / "live_protocol_manifest.json")
    original_calibration = read(ORIGINAL / "calibration_results.json")
    recovery_calibration = read(RECOVERY / "calibration_results.json")
    original_ref = read(ORIGINAL / "reference_benchmark.json")
    recovery_ref = read(RECOVERY / "reference_benchmark.json")
    optimum = max(original_ref.items(), key=lambda item: item[1]["quality"])
    reference = {"configuration": optimum[0], "quality": optimum[1]["quality"]}

    comparable_fields = [
        "source_fingerprint", "seed", "subset_counts", "subset_ids",
        "initial_strategy_space", "budget", "final_assessment_leakage_check",
    ]
    comparability = {
        field: original_manifest.get(field) == recovery_manifest.get(field)
        for field in comparable_fields
    }
    comparability.update(
        {
            "subset_manifest_sha256": sha256(ORIGINAL / "subset_manifest.json")
            == sha256(RECOVERY / "subset_manifest.json"),
            "reference_benchmark_sha256": sha256(ORIGINAL / "reference_benchmark.json")
            == sha256(RECOVERY / "reference_benchmark.json"),
            "strategy_space": original_protocol.get("strategy_space")
            == recovery_protocol.get("strategy_space"),
            "shared_initial_evaluations": original_protocol.get("shared_initial_evaluations")
            == recovery_protocol.get("shared_initial_evaluations"),
            "budget_full_evaluations": original_protocol.get("budget_full_evaluations")
            == recovery_protocol.get("budget_full_evaluations"),
            "cost_specification": original_protocol.get("cost_specification")
            == recovery_protocol.get("cost_specification"),
            "observation_noise": original_calibration.get("observation_noise")
            == recovery_calibration.get("observation_noise"),
        }
    )
    comparability["exact_paired_conditions"] = all(comparability.values())

    original_policies = {p["agent"]: p for p in policy_results(ORIGINAL)}
    recovery_policies = {p["agent"]: p for p in policy_results(RECOVERY)}
    summaries = [
        summarize_policy(agent, original_policies[agent], reference)
        for agent in ["A1_deterministic", "A2_conventional_llm", "A3_independent_bayesian", "A4_structured_bayesian"]
    ]
    summaries.append(summarize_policy("A5_full_basda", recovery_policies["A5_full_basda"], reference))
    a4 = original_policies["A4_structured_bayesian"]
    a5 = recovery_policies["A5_full_basda"]
    a4_actions = [d.get("candidate_id") for d in a4.get("decisions", [])]
    a5_actions = [d.get("candidate_id") for d in a5.get("decisions", [])]

    first_a5_acquisition = a5.get("acquisition_history", [None])[0]
    if first_a5_acquisition:
        values = {v["action_id"]: v for v in first_a5_acquisition["acquisition_values"]}
        selected = values[first_a5_acquisition["selected_action"]]
        first_acq_summary = {
            "cost_before_selection": first_a5_acquisition["cost_before_selection"],
            "selected_action": first_a5_acquisition["selected_action"],
            "selected_evsi": selected["evsi"],
            "selected_monte_carlo_se": selected["monte_carlo_se"],
            "selected_posterior_expected_quality": first_a5_acquisition["posterior_expected_quality"],
            "selected_posterior_uncertainty": first_a5_acquisition["posterior_uncertainty"],
            "covariance_model_probabilities": first_a5_acquisition["covariance_model_probabilities"],
            "acquisition_seed": first_a5_acquisition["acquisition_seed"],
            "acquisition_runtime_seconds": first_a5_acquisition["acquisition_runtime_seconds"],
        }
    else:
        first_acq_summary = None

    combined = {
        "audit_type": "F8.4 first paired replicate final recovery audit",
        "status": "completed_via_separate_A5_technical_recovery",
        "source_artifacts": {
            "original": str(ORIGINAL.relative_to(ROOT)),
            "a5_recovery": str(RECOVERY.relative_to(ROOT)),
            "prior_audit_preserved": str((ROOT / "outputs/basda_f8_4_audit").relative_to(ROOT)),
        },
        "original_incomplete_provenance_preserved": True,
        "no_additional_api_calls_or_scientific_reruns": True,
        "reference_benchmark": reference,
        "paired_comparability": comparability,
        "calibration_cost_specifications": {
            "original": original_protocol.get("cost_specification"),
            "a5_recovery": recovery_protocol.get("cost_specification"),
        },
        "policy_summaries": summaries,
        "a4_a5_comparison": {
            "a4_action_sequence": a4_actions,
            "a5_action_sequence": a5_actions,
            "identical_scientific_trajectory": a4_actions == a5_actions,
            "interpretation": "A5 feedback was advisory and did not alter the fixed strategy space, posterior, or EVSI selection; no incremental allocation benefit is attributable to A5.",
        },
        "a5_bayesian_mechanism_audit": {
            "posterior_model": (a5.get("posterior") or {}).get("model"),
            "posterior_covariance_shape": (a5.get("posterior") or {}).get("covariance_shape"),
            "first_adaptive_selection": first_acq_summary,
            "direct_evidence_limit": "A3/A4 posterior acquisition diagnostics were not persisted in the original run; only A5 persisted acquisition diagnostics are reported here.",
        },
        "readiness": {
            "decision": "FAIL",
            "reason": "The A5 recovery has valid live feedback and an identical action trajectory to A4, but the saved calibration-derived cost specification differs from the original A1-A4 run, so exact paired experimental conditions are not verified.",
            "remaining_replicates_not_launched": True,
            "seeds": [20261229, 20261329, 20261429, 20261529],
            "maximum_provider_requests_per_replicate": 20,
        },
    }
    (OUT / "combined_results_manifest.json").write_text(json.dumps(combined, indent=2) + "\n")
    (OUT / "a5_feedback_audit.json").write_text(json.dumps(summarize_policy("A5_full_basda", a5, reference)["feedback_audit"], indent=2) + "\n")
    (OUT / "readiness.json").write_text(json.dumps(combined["readiness"], indent=2) + "\n")
    print(json.dumps({"output_dir": str(OUT), "readiness": combined["readiness"], "exact_paired_conditions": comparability["exact_paired_conditions"]}, indent=2))


if __name__ == "__main__":
    main()
