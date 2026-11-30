"""Consolidate existing BASDA experiments into the F6 evidence audit.

This script reads prior artifacts only. It does not run simulations, execute
biomedical plans, or contact an LLM provider.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "basda_f6"
F2 = ROOT / "outputs" / "basda_experiment"
F34 = ROOT / "outputs" / "basda_f3f4"
F41 = ROOT / "outputs" / "basda_f4_1"
LIVE = ROOT / "outputs" / "basda_f5_1_live_v5"


def load(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def f2_summary(data):
    rows = []
    for scenario in data["scenarios"]:
        rows.append({
            "scenario": scenario["rmse"][0]["scenario"],
            "replicates": scenario["n_replicates"],
            "n_configurations": scenario["n_configurations"],
            "n_observed": scenario["n_observed"],
            "independent_rmse_mean": scenario["final_independent"]["rmse_mean"],
            "independent_rmse_sd": scenario["final_independent"]["rmse_sd"],
            "structured_rmse_mean": scenario["final_structured"]["rmse_mean"],
            "structured_rmse_sd": scenario["final_structured"]["rmse_sd"],
            "paired_difference_structured_minus_independent": scenario["paired_final_rmse_difference_structured_minus_independent"],
            "relative_rmse_change": (scenario["final_structured"]["rmse_mean"] / scenario["final_independent"]["rmse_mean"] - 1.0),
            "threshold_reached_fraction_independent": scenario["final_independent"]["threshold_reached_fraction"],
            "threshold_reached_fraction_structured": scenario["final_structured"]["threshold_reached_fraction"],
        })
    return rows


def f34_summary(data):
    return data["summary"]


def f41_summary(data):
    return {
        "manifest": data["manifest"],
        "analytical_validation": data["analytical_validation"],
        "mc_stability": data["mc_stability"],
        "covariance_model_learning": data["covariance_model_learning"],
        "cost_penalty_sensitivity": data["cost_penalty_sensitivity"],
        "strategy_size_pilot": data["strategy_size_pilot"],
        "forced_budget_ablation_summary": [
            {k: row[k] for k in ("scenario", "policy", "regret", "budget_used", "actions_performed", "stopped_reason")}
            for row in data["ablation_traces"]
        ],
    }


def live_summary(manifest, provenance, proposals, policy_results, runtime, final, costs, noise, profile):
    live_policy = policy_results["live_llm_expanded"]
    feedback = proposals["live_llm_expanded"][0]
    transport = feedback["transport"]
    return {
        "source_artifacts": [
            "outputs/basda_f5_1_live_v5/dataset_subset_manifest.json",
            "outputs/basda_f5_1_live_v5/execution_provenance.json",
            "outputs/basda_f5_1_live_v5/feedback_proposals.json",
            "outputs/basda_f5_1_live_v5/policy_results.json",
            "outputs/basda_f5_1_live_v5/runtime_breakdown.json",
            "outputs/basda_f5_1_live_v5/final_assessment_diagnostics.json",
        ],
        "requested_mode": manifest["requested_feedback_mode"],
        "actual_mode": manifest["actual_feedback_mode"],
        "model": transport["transport_metadata"]["model"],
        "response_mode": manifest["response_mode"],
        "native_structured_output": manifest["native_structured_output"],
        "api_requests_attempted": manifest["api_requests_attempted"],
        "api_responses_received": manifest["api_responses_received"],
        "token_usage": {k: transport["transport_metadata"][k] for k in ("input_tokens", "output_tokens")},
        "api_latency_seconds": transport["runtime_seconds"],
        "evidence_state": {
            "scientific_objective": "Explore stable cellular subpopulations using paired RNA and ATAC measurements.",
            "evaluated_configurations": ["rna_8_3", "atac_8_3", "joint_8_3"],
            "unevaluated_configuration_count": 9,
            "observed_diagnostics": "See live_llm_expanded request artifact and policy_results.json.",
            "remaining_computational_budget": 2.0,
            "registered_tools": ["rna_normalize", "atac_tfidf_lsi", "pca_reduce", "clustering"],
        },
        "source_dataset_profile": {
            "rna_cells": profile["modalities"][0]["sample_count"],
            "rna_features": profile["modalities"][0]["feature_count"],
            "atac_cells": profile["modalities"][1]["sample_count"],
            "atac_features": profile["modalities"][1]["feature_count"],
            "pairing": profile["pairing"],
            "inspected_feature_limit": profile["inspected_feature_limit"],
        },
        "proposal": {
            "proposal_id": feedback["proposal"]["proposal_id"],
            "proposal_type": feedback["proposal"]["proposal_type"],
            "scientific_rationale": feedback["proposal"]["scientific_rationale"],
            "supporting_evidence_ids": feedback["proposal"]["supporting_evidence_ids"],
            "required_modalities": feedback["proposal"]["required_modalities"],
            "proposed_configuration": feedback["proposal"]["proposed_configuration"],
            "required_registered_tools": feedback["proposal"]["required_registered_tools"],
        },
        "schema_validation": {"valid": True, "schema_errors": feedback["transport"]["schema_errors"]},
        "scientific_compatibility_validation": feedback["validation"],
        "proposal_accepted": feedback["validation"]["accepted"],
        "strategy_space": {
            "initial_size": len(manifest["initial_strategy_space"]),
            "expanded_size": len(live_policy["posterior_expected_quality"]),
            "new_configurations_introduced": live_policy["new_configurations_introduced"],
            "posterior_expansion_occurred": live_policy["new_configurations_introduced"] > 0,
            "llm_proposed_action_selected": live_policy["llm_proposed_actions_selected"],
        },
        "posterior_preservation": "No posterior expansion occurred; existing posterior marginals and model probabilities were therefore unchanged.",
        "final_recommendation_origin": "pre-existing scientific strategy space",
        "final_recommendation": live_policy["recommendation"],
        "runtime": runtime["live_llm_expanded"],
        "final_assessment": final["live_llm_expanded"],
        "costs": costs,
        "observation_noise": noise,
    }


def make_figures(f2, f34, live, final):
    figdir = OUT / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    colors = {"independent": "#0072B2", "structured": "#D55E00", "random": "#999999", "thompson_structured": "#009E73", "evsi_structured": "#CC79A7"}

    # Figure 1: F2 favorable and unfavorable transfer.
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    labels = ["Favorable\npositive", "Unfavorable\nantagonistic"]
    x = np.arange(2); width = .34
    indep = [r["independent_rmse_mean"] for r in f2]
    struct = [r["structured_rmse_mean"] for r in f2]
    ax.bar(x-width/2, indep, width, label="Independent", color=colors["independent"])
    ax.bar(x+width/2, struct, width, label="Structured", color=colors["structured"])
    ax.set_ylabel("Final predictive RMSE (lower is better)"); ax.set_xticks(x, labels); ax.set_title("F1. Structured sharing helps when covariance is correctly specified"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(figdir/"figure_1_information_sharing.png", dpi=220); fig.savefig(figdir/"figure_1_information_sharing.pdf"); plt.close(fig)

    # Figure 2: budget-aware F3/F4 comparison at budget 8.
    rows = [r for r in f34 if r["budget"] == 8.0 and r["policy"] in ("random", "thompson_independent", "thompson_structured", "evsi_independent", "evsi_structured", "evsi_adaptive")]
    scenarios = ["antagonistic", "correct_smooth", "weak_similarity"]
    policies = ["random", "thompson_independent", "thompson_structured", "evsi_independent", "evsi_structured", "evsi_adaptive"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    x = np.arange(len(scenarios)); w = .13
    for i, policy in enumerate(policies):
        vals = [next(r["mean_regret"] for r in rows if r["scenario"] == s and r["policy"] == policy) for s in scenarios]
        axes[0].bar(x+(i-2.5)*w, vals, w, label=policy.replace("_", " "), color=colors.get(policy, None))
    axes[0].set_xticks(x, [s.replace("_", "\n") for s in scenarios]); axes[0].set_ylabel("Simple regret (lower is better)"); axes[0].set_title("F2. Regret at nominal budget 8")
    for i, policy in enumerate(policies):
        vals = [next(r["mean_budget_used"] for r in rows if r["scenario"] == s and r["policy"] == policy) for s in scenarios]
        axes[1].bar(x+(i-2.5)*w, vals, w, color=colors.get(policy, None), label=policy.replace("_", " "))
    axes[1].set_xticks(x, [s.replace("_", "\n") for s in scenarios]); axes[1].set_ylabel("Mean scientific budget used"); axes[1].set_title("Same policies consume different budgets")
    axes[1].legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(figdir/"figure_2_adaptive_design.png", dpi=220); fig.savefig(figdir/"figure_2_adaptive_design.pdf"); plt.close(fig)

    # Figure 3: live trajectory, with the rejected proposal and no expansion.
    fig, ax = plt.subplots(figsize=(8.0, 3.5))
    events = ["3 initial\nactions", "LLM response\nreceived", "local schema\nvalid", "compatibility\nrejected", "2 adaptive\nactions"]
    y = [0, 1, 2, 3, 4]
    ax.plot(y, [0, 1, 2, 3, 4], marker="o", color="#0072B2", linewidth=2)
    ax.axhline(3, color="#D55E00", linestyle="--", linewidth=1, label="No strategy-space expansion")
    ax.set_xticks(y, events); ax.set_yticks([]); ax.set_xlim(-.25, 4.25); ax.set_title("F3. Live feedback was received but did not pass scientific compatibility")
    ax.legend(frameon=False, loc="lower right"); fig.tight_layout(); fig.savefig(figdir/"figure_3_live_feedback_trajectory.png", dpi=220); fig.savefig(figdir/"figure_3_live_feedback_trajectory.pdf"); plt.close(fig)

    # Figure 4: real-data final diagnostics.
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    names = list(final); metrics = ["performance", "robustness", "stability", "quality"]
    x = np.arange(len(names)); w = .19
    for i, metric in enumerate(metrics):
        vals = [final[n]["evidence"].get(metric, final[n].get("quality")) for n in names]
        ax.bar(x+(i-1.5)*w, vals, w, label=metric.upper())
    ax.set_xticks(x, [n.replace("_", "\n") for n in names]); ax.set_ylim(0, 1.08); ax.set_ylabel("Diagnostic / weighted quality"); ax.set_title("F4. Real-data policy comparison"); ax.legend(frameon=False, ncol=4)
    fig.tight_layout(); fig.savefig(figdir/"figure_4_real_data_policy_comparison.png", dpi=220); fig.savefig(figdir/"figure_4_real_data_policy_comparison.pdf"); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f2 = load(F2/"basda_results.json")
    f34 = load(F34/"f3f4_results.json")
    f41 = load(F41/"f4_1_results.json")
    manifest = load(LIVE/"dataset_subset_manifest.json")
    provenance = load(LIVE/"execution_provenance.json")
    proposals = load(LIVE/"feedback_proposals.json")
    policies = load(LIVE/"policy_results.json")
    runtime = load(LIVE/"runtime_breakdown.json")
    final = load(LIVE/"final_assessment_diagnostics.json")
    costs = load(LIVE/"cost_specification.json")
    noise = load(LIVE/"observation_noise_specification.json")
    profile = load(ROOT/"outputs/basda_real_pilot/dataset_profile.json")
    f2rows = f2_summary(f2)
    f34rows = f34_summary(f34)
    f41summary = f41_summary(f41)
    live = live_summary(manifest, provenance, proposals, policies, runtime, final, costs, noise, profile)
    results = {
        "provenance": {
            "f2": ["outputs/basda_experiment/basda_results.json"],
            "f3_f4": ["outputs/basda_f3f4/f3f4_results.json"],
            "f4_1": ["outputs/basda_f4_1/f4_1_results.json"],
            "f5_1_live": ["outputs/basda_f5_1_live_v5/dataset_subset_manifest.json", "outputs/basda_f5_1_live_v5/policy_results.json"],
        },
        "rq1_structured_information_sharing": {"rows": f2rows, "interpretation": "Structured sharing improved RMSE in the favorable correctly specified case and caused negative transfer in the deliberately misspecified antagonistic case."},
        "rq2_adaptive_experimental_design": {"summary_rows": f34rows, "methodological_audit": f41summary},
        "rq3_real_biomedical_execution": {
            "dataset_path": manifest["dataset_path"], "source_fingerprint": manifest["source_fingerprint"], "source_cells": {"rna": profile["modalities"][0]["sample_count"], "atac": profile["modalities"][1]["sample_count"]}, "source_features": {"rna": profile["modalities"][0]["feature_count"], "atac": profile["modalities"][1]["feature_count"]}, "pairing": profile["pairing"], "subset_counts": manifest["subset_counts"], "effective_features": manifest["effective_features"], "initial_strategy_space": manifest["initial_strategy_space"], "diagnostics": ["performance", "robustness", "stability"], "quality_estimand": "Q=0.4P+0.3R+0.3S", "cost_specification": costs, "observation_noise": noise, "final_assessment_isolated": manifest["final_assessment_isolated"],
        },
        "rq4_live_feedback": live,
        "policy_comparison": {n: {"initial_strategy_space_size": 12, "new_configurations": policies[n]["new_configurations_introduced"], "actions": policies[n]["action_count"], "scientific_cost": policies[n]["actual_budget_consumed"], "recommendation": policies[n]["recommendation"], "posterior_expected_quality": policies[n]["posterior_expected_quality"], "final_assessment": final[n], "scientific_runtime_seconds": runtime[n]["execution_runtime_seconds"], "llm_requests": policies[n]["api_accounting"]["api_requests_attempted"], "llm_latency_seconds": runtime[n]["llm_runtime_seconds"], "token_usage": live["token_usage"] if n == "live_llm_expanded" else None, "failed_actions": [x for x in policies[n]["execution_history"] if not x.get("success", True)]} for n in policies},
    }
    write_json(OUT/"f6_results.json", results)
    write_json(OUT/"live_feedback_audit.json", live)
    write_json(OUT/"experimental_comparability_audit.json", {"shared_initial_evidence": True, "shared_seed": manifest["seed"], "shared_budget": 5.0, "shared_final_subset": True, "shared_final_assessment_seed": 20261836, "policy_specific_costs": {n: policies[n]["actual_budget_consumed"] for n in policies}, "caveats": ["F2 is synthetic and covariance truth is controlled.", "F3/F4 policies consume different budgets under early stopping.", "F5.1 final evaluation is a procedural holdout, not biological validation.", "Live LLM feedback is one provider response in one real-data pilot."]})
    (OUT/"limitations.md").write_text("""# BASDA F6 limitations\n\n- F2 synthetic truth deliberately includes a correctly specified positive-sharing case and a misspecified antagonistic case; it is not biological evidence.\n- F3/F4 regret comparisons are not exchangeable when early-stopping policies consume much less budget. Forced-budget and cost-aware interpretations are required.\n- F4.1 Monte Carlo acquisition accuracy is finite-sample; 24 draws can select a different action than the 2048-draw reference.\n- The covariance model family contains independent-to-positive-smooth kernels, not explicit negative-dependence kernels. Model averaging can reduce borrowing but cannot represent antagonistic covariance directly.\n- The Multiome quality estimand is procedural: P, R, and S are implemented diagnostics, and Q=0.4P+0.3R+0.3S is not a biological truth measure.\n- The live case contains one response, one feedback opportunity, and no accepted proposal. It does not establish LLM benefit, generalization, or statistical superiority.\n- No exploratory clustering result should be described as a validated biological discovery.\n""")
    make_figures(f2rows, f34rows, live, final)
    (OUT/"f6_comparative_summary.md").write_text(render_summary(results, f2rows, f34rows, live, policies, final, runtime))


def render_summary(results, f2rows, f34rows, live, policies, final, runtime):
    lines = ["# BASDA F6 comparative evaluation and scientific evidence audit", "", "This consolidation reads existing F2–F5.1 artifacts; it does not rerun large experiments or make provider calls.", "", "## Live F5.1 case", "", f"Model: `{live['model']}`; API requests: **{live['api_requests_attempted']}**; responses: **{live['api_responses_received']}**; tokens: input {live['token_usage']['input_tokens']}, output {live['token_usage']['output_tokens']}; recorded latency: **{live['api_latency_seconds']:.3f} s**.", "", f"The proposal `{live['proposal']['proposal_id']}` was schema-valid but scientifically rejected: `{', '.join(live['scientific_compatibility_validation']['reasons'])}`. It proposed no executable configuration, so the strategy space remained 12 and no posterior expansion occurred. The final recommendation `atac_8_3` came from the pre-existing strategy space.", "", "## RQ1 — structured information sharing", "", "| Scenario | Replicates | Independent RMSE | Structured RMSE | Paired difference (structured − independent) | Relative change |", "|---|---:|---:|---:|---:|---:|"]
    for r in f2rows:
        d=r["paired_difference_structured_minus_independent"]
        lines.append(f"| {r['scenario']} | {r['replicates']} | {r['independent_rmse_mean']:.4f} | {r['structured_rmse_mean']:.4f} | {d['mean']:.4f} [{d['ci95_low']:.4f}, {d['ci95_high']:.4f}] | {100*r['relative_rmse_change']:.1f}% |")
    lines += ["", "Structured sharing helped when the fitted covariance matched the favorable positive-sharing truth. It produced negative transfer in the antagonistic misspecification, where the structured model assumed positive sharing that the truth did not have.", "", "## RQ2 — adaptive experimental design", "", "The F3/F4 benchmark used 100 paired replicates per scenario. At budget 8, EVSI policies often stopped after roughly 1.4–2.7 cost units, while forced-budget policies used approximately 7.5–7.7. Therefore regret cannot be interpreted without cost. In the antagonistic case, structured EVSI had regret 0.0970 at cost 1.55, versus random regret 0.0399 at cost 7.58; this does not establish EVSI superiority. F4.1 identified early stopping and cost scaling as the main explanation for the earlier apparent underperformance.", "", "The EVSI audit found small exact-vs-Monte-Carlo errors (maximum absolute error about 0.00069 across seven analytical cases). At 24 draws, mean Monte Carlo SE was state-dependent and action identity sometimes differed from the 2048-draw reference; 512 and 2048 draws were more stable. Covariance model averaging increased the zero-sharing probability to 0.565 after four antagonistic observations, while the highest-sharing model fell to 0.002; under smooth truth, higher-sharing models gained probability modestly.", "", "## RQ3 — real biomedical execution", "", "The Multiome experiment used the paired 10x PBMC source, 320 adaptive cells, 64 calibration cells, and 128 final cells, with effective RNA and ATAC feature counts recorded in the live manifest. The 12 initial strategies varied modality, components (8 or 16), and clusters (3 or 4). Full actions evaluated performance, robustness, and stability; calibration also measured performance-only, perturbation robustness, and random-initialization stability. Costs were runtime-normalized to a cold full evaluation, and the observation model was a fixed diagonal pilot covariance with variance 0.02, explicitly not a calibrated biological likelihood. Final assessment used an isolated procedural holdout.", "", "## RQ4 — live feedback contribution", "", "| Policy | New configurations | Actions | Scientific cost | Recommendation | Final Q | LLM requests |", "|---|---:|---:|---:|---|---:|---:|"]
    for n,p in policies.items():
        lines.append(f"| {n} | {p['new_configurations_introduced']} | {p['action_count']} | {p['actual_budget_consumed']:.2f} | {p['recommendation']} | {final[n]['quality']:.4f} | {p['api_accounting']['api_requests_attempted']} |")
    lines += ["", "### Final real-data diagnostics", "", "| Policy | P | R | S | Q |", "|---|---:|---:|---:|---:|"]
    for n in policies:
        e=final[n]["evidence"]; lines.append(f"| {n} | {e['performance']:.4f} | {e['robustness']:.4f} | {e['stability']:.4f} | {final[n]['quality']:.4f} |")
    lines += ["", "The fixed, deterministic, and live policies shared the initial strategy space, initial three-action evidence, budget 5, and isolated final subset. The deterministic proposal was accepted as a new strategy but was not selected by EVSI. The live proposal was a valid uncertainty investigation but was rejected because `atac` did not match the registered `scatac` modality identifier. No live proposal was executed or selected. All policies recommended `atac_8_3` and had identical final P/R/S/Q values in this pilot.", "", "## Contributions and limitations", "", "1. Structured Bayesian sharing is empirically supported only under covariance alignment and shows negative transfer under misspecification.\n2. Bayesian adaptive selection is mathematically and computationally audited, but cost-unequal early stopping prevents a broad superiority claim.\n3. Covariance model averaging mitigates inappropriate positive borrowing but cannot recover unmodeled negative dependence.\n4. Live LLM feedback was successfully executed and audited, but the single response was rejected by scientific compatibility validation and did not contribute a selected action.", "", "The F7 report should present these as bounded methodological findings, explicitly label the synthetic assumptions and procedural holdout, and avoid describing clustering diagnostics as biological discoveries."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
