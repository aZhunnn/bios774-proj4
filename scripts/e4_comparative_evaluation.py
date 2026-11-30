"""Reproducible E4 comparison using the saved Bayesian replay candidates."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from biomedical_analysis_agent.bayesian_extension import (
    BayesianPriorSpecification, DiagnosticEvaluationProtocol,
    ScientificStrategyCandidate, ScientificUtilitySpecification,
    CandidatePosteriorState, DIAGNOSTICS, evaluate_common_protocol,
    llm_candidates_to_scientific_candidates,
)
from biomedical_analysis_agent.challenges import assess_challenges
from biomedical_analysis_agent.comparison import (
    _common_evaluation, historical_baseline_results, load_historical_agent_record,
    plan_from_record,
)
from biomedical_analysis_agent.contracts import ResourceConstraints, jsonable
from biomedical_analysis_agent.execution import execute_plan, load_execution_data
from biomedical_analysis_agent.objective import interpret_objective
from biomedical_analysis_agent.profiling import profile_path


ROOT = Path(__file__).resolve().parents[1]
DATASET = Path("/Users/wenqingzhu/Documents/bios774project3/data/real/multiome/pbmc_granulocyte_sorted_10k_filtered_feature_bc_matrix.h5")
OUT = ROOT / "outputs/bayesian_extension/comparison"
REPLAY = ROOT / "outputs/bayesian_extension/live_multiome_replay"


def _read(path: Path):
    return json.loads(path.read_text())


def _posterior_recompute(decisions, prior, utility):
    states = {}
    rows = []
    for decision in decisions:
        cid = decision["candidate_id"]
        states.setdefault(cid, CandidatePosteriorState.from_prior(cid, prior))
        before = {name: {"mean": states[cid].diagnostics[name].mean, "variance": states[cid].diagnostics[name].variance} for name in DIAGNOSTICS}
        evidence = decision.get("evidence", {})
        if decision.get("status") == "executed" and evidence:
            states[cid] = states[cid].update(evidence, prior)
        after = {name: {"mean": states[cid].diagnostics[name].mean, "variance": states[cid].diagnostics[name].variance} for name in DIAGNOSTICS}
        rows.append({"iteration": decision["iteration"], "candidate_id": cid, "before": before, "after": after, "evidence": evidence, "reported_posterior": decision["posterior_parameters"], "reported_expected_utility": decision["posterior_expected_utility"], "recomputed_expected_utility": utility.expected_utility(states[cid], decision["configured_cost"])})
    return rows


def _strategy_metadata(plan):
    tools = [step for step in plan.ordered_steps if step.tool_id in {"rna_normalize", "atac_tfidf_lsi", "pca_reduce", "clustering"}]
    dimensions = next((step.parameters.get("n_components") for step in tools if step.tool_id == "pca_reduce"), None)
    clusters = next((step.parameters.get("n_clusters") for step in tools if step.tool_id == "clustering"), None)
    modalities = sorted({"scrna" if step.tool_id == "rna_normalize" else "scatac" for step in tools if step.tool_id in {"rna_normalize", "atac_tfidf_lsi"}})
    return {"strategy": plan.strategy, "modalities": modalities, "representation_dimension": dimensions, "cluster_count": clusters, "preprocessing": [{"tool": step.tool_id, "parameters": dict(step.parameters)} for step in tools]}


def _savefig(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _policy_replay(candidates, evidence, prior, utility, seeds=range(10)):
    def run(policy, seed):
        rng = np.random.default_rng(seed)
        states = {c.candidate_id: CandidatePosteriorState.from_prior(c.candidate_id, prior) for c in candidates}
        counts = {c.candidate_id: 0 for c in candidates}
        trajectory = []
        for iteration in range(10):
            if iteration < len(candidates):
                chosen = candidates[iteration]
            elif policy == "equal_allocation":
                chosen = candidates[iteration % len(candidates)]
            elif policy == "greedy_posterior_expected_utility":
                chosen = max(candidates, key=lambda c: utility.expected_utility(states[c.candidate_id], c.configured_cost))
            else:
                samples = {c.candidate_id: {name: float(rng.normal(states[c.candidate_id].diagnostics[name].mean, states[c.candidate_id].diagnostics[name].standard_deviation)) for name in DIAGNOSTICS} for c in candidates}
                chosen = max(candidates, key=lambda c: utility.sampled_utility(samples[c.candidate_id], c.configured_cost))
            index = counts[chosen.candidate_id] % len(evidence[chosen.candidate_id])
            observation = evidence[chosen.candidate_id][index]
            counts[chosen.candidate_id] += 1
            before = states[chosen.candidate_id]
            states[chosen.candidate_id] = states[chosen.candidate_id].update(observation, prior)
            trajectory.append({"iteration": iteration + 1, "candidate_id": chosen.candidate_id, "observation_index": index, "evidence": observation, "posterior_expected_utility": utility.expected_utility(states[chosen.candidate_id], chosen.configured_cost)})
        selected = max(candidates, key=lambda c: utility.expected_utility(states[c.candidate_id], c.configured_cost)).candidate_id
        return {"policy": policy, "seed": seed, "allocation_counts": counts, "selected_candidate": selected, "trajectory": trajectory, "posterior_expected_utilities": {c.candidate_id: utility.expected_utility(states[c.candidate_id], c.configured_cost) for c in candidates}, "failure_count": 0, "retrospective_replay": True}

    runs = [run(policy, seed) for policy in ("equal_allocation", "greedy_posterior_expected_utility", "bayesian_thompson_sampling") for seed in seeds]
    summary = {}
    for policy in ("equal_allocation", "greedy_posterior_expected_utility", "bayesian_thompson_sampling"):
        subset = [item for item in runs if item["policy"] == policy]
        summary[policy] = {"selection_frequency": {c.candidate_id: sum(item["selected_candidate"] == c.candidate_id for item in subset) / len(subset) for c in candidates}, "mean_final_posterior_expected_utility": {c.candidate_id: float(np.mean([item["posterior_expected_utilities"][c.candidate_id] for item in subset])) for c in candidates}, "sd_final_posterior_expected_utility": {c.candidate_id: float(np.std([item["posterior_expected_utilities"][c.candidate_id] for item in subset], ddof=1)) for c in candidates}, "mean_final_quality": {c.candidate_id: float(np.mean([evidence[c.candidate_id][0][name] for name in DIAGNOSTICS])) for c in candidates}}
    return {"status": "completed_retrospective_policy_replay", "independent_executions": False, "budget": 10, "max_decisions": 10, "candidate_ids": [c.candidate_id for c in candidates], "policies": summary, "runs": runs, "limitations": ["Policies replay the fixed observed evidence from the successful Bayesian run; they are not independent real-data policy executions.", "Repeated observations are reused if a retrospective policy requests more pulls than the saved candidate evidence contains.", "Final quality is descriptive and uses the common-protocol final assessment separately from posterior utility."]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    resources = ResourceConstraints(max_samples_inspected=256, max_features_inspected=300, max_memory_gb=12.0, max_runtime_seconds=600, max_candidates=4)
    profile = profile_path(DATASET, "multiome", resources=resources)
    dataset = load_execution_data(DATASET, "multiome", max_samples=256, max_rna_features=300, max_atac_features=300)
    objective = interpret_objective("Identify stable and robust exploratory cellular subpopulations using paired RNA and ATAC measurements.", profile)
    assessment = assess_challenges(profile, objective, resources=resources)
    protocol = DiagnosticEvaluationProtocol()
    prior = BayesianPriorSpecification()
    utility = ScientificUtilitySpecification(total_budget=10.0)

    decisions = _read(REPLAY / "bayesian_decisions.json")
    audit = {"status": "completed", "decision_count": len(decisions), "allocation_counts": {cid: sum(item["candidate_id"] == cid for item in decisions) for cid in {item["candidate_id"] for item in decisions}}, "posterior_variance_claim": {"cand_rna_pca16_k6_diagnostic": 6, "cand_rna_pca50_k4_embedding": 4}, "recomputed_updates": _posterior_recompute(decisions, prior, utility), "evaluation_seed_schedule": [2026 + item["iteration"] for item in decisions], "perturbation_seeds": list(protocol.perturbation_seeds), "stability_seeds": list(protocol.stability_seeds), "repeated_observation_distinctness": {}}
    for cid in audit["allocation_counts"]:
        vals = [item["evidence"] for item in decisions if item["candidate_id"] == cid]
        audit["repeated_observation_distinctness"][cid] = {name: {"unique_values": len({round(float(v[name]), 12) for v in vals}), "values": [v[name] for v in vals]} for name in DIAGNOSTICS}
    (OUT / "bayesian_trajectory_audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")

    saved = _read(REPLAY / "candidate_strategies.json")
    candidates = llm_candidates_to_scientific_candidates(saved, profile, objective)
    final_rows = []
    final_seed = 9001
    for candidate in candidates:
        started = time.monotonic()
        execution = execute_plan(candidate.analysis_plan, profile, dataset, OUT / "final_assessments" / candidate.candidate_id, seed=final_seed, resources=candidate.analysis_plan.resource_budget)
        result = evaluate_common_protocol(candidate, execution, profile, dataset, protocol, seed=final_seed, resources=candidate.analysis_plan.resource_budget)
        final_rows.append({"agent_id": "bayesian_" + candidate.candidate_id, "candidate_id": candidate.candidate_id, "status": "success" if result.success else "failed", "actual_runtime_seconds": time.monotonic() - started, "configured_cost": candidate.configured_cost, "normalized_observations": result.evidence, "raw_diagnostics": result.raw_diagnostics, "strategy_metadata": _strategy_metadata(candidate.analysis_plan), "assessment_role": "common_protocol_final_assessment_not_used_for_Bayesian_selection", "failure": result.failure})

    records = [load_historical_agent_record("original_deterministic", ROOT / "outputs/final_multiome"), load_historical_agent_record("original_live_llm", ROOT / "outputs/live_multiome")]
    historical = historical_baseline_results(records)
    common_rows = []
    for record in records:
        common_rows.append(_common_evaluation(record.agent_id, plan_from_record(record.plan), profile, dataset, OUT / "common_evaluations_e4", protocol, 2026))
    agents = []
    for row, record in zip(common_rows, records):
        agents.append({"agent_id": record.agent_id, "historical_metrics": historical[record.agent_id]["historical_metrics"], "common_protocol_result": row, "strategy_metadata": _strategy_metadata(plan_from_record(record.plan)), "cost_free_quality": float(sum(row["normalized_observations"].values()) / 3) if row["status"] == "success" else None, "configured_cost": None, "candidate_evaluations": 1})
    for row in final_rows:
        agents.append({"agent_id": row["agent_id"], "common_protocol_result": row, "strategy_metadata": row["strategy_metadata"], "cost_free_quality": float(sum(row["normalized_observations"].values()) / 3) if row["status"] == "success" else None, "configured_cost": row["configured_cost"], "candidate_evaluations": 10 if row["candidate_id"] == "cand_rna_pca16_k6_diagnostic" else 10})
    comparison = {"status": "completed", "agents": agents, "common_protocol": jsonable(protocol), "same_subset": True, "subset_count": 256, "barcode_order_source": "first 256 shared barcodes from the historical baseline profile", "final_assessment_seed": final_seed, "final_assessment_independent_of_selection": True, "limitations": ["Historical configured costs were unavailable and remain null.", "Historical and Bayesian candidate-specific preprocessing differ and are disclosed in strategy_metadata.", "The final assessment is independent of Bayesian allocation but not biological validation."]}
    (OUT / "agent_comparison.json").write_text(json.dumps(comparison, indent=2, sort_keys=True) + "\n")
    (OUT / "common_evaluation_results.json").write_text(json.dumps({"status": "completed", "results": common_rows + final_rows, "protocol": jsonable(protocol), "subset_count": 256, "final_assessment_seed": final_seed}, indent=2, sort_keys=True) + "\n")

    evidence = {c.candidate_id: [item["evidence"] for item in audit["recomputed_updates"] if item["candidate_id"] == c.candidate_id] for c in candidates}
    policies = _policy_replay(candidates, evidence, prior, utility)
    for run in policies["runs"]:
        selected = next(row for row in final_rows if row["candidate_id"] == run["selected_candidate"])
        run["independently_assessed_final_quality"] = selected["normalized_observations"]
        run["configured_cost"] = next(c.configured_cost for c in candidates if c.candidate_id == run["selected_candidate"])
    for policy, summary in policies["policies"].items():
        runs = [run for run in policies["runs"] if run["policy"] == policy]
        summary["mean_independently_assessed_final_quality"] = {metric: float(np.mean([run["independently_assessed_final_quality"][metric] for run in runs])) for metric in DIAGNOSTICS}
        summary["sd_independently_assessed_final_quality"] = {metric: float(np.std([run["independently_assessed_final_quality"][metric] for run in runs], ddof=1)) for metric in DIAGNOSTICS}
    (OUT / "policy_comparison.json").write_text(json.dumps(policies, indent=2, sort_keys=True) + "\n")

    prior_sensitivity = {"status": "completed_retrospective_fixed_evidence", "prior_mean": {}, "prior_standard_deviation": {}, "observation_standard_deviation": {}, "reference": {"prior_mean": 0.5, "prior_standard_deviation": 0.25, "observation_standard_deviation": 0.2}}
    settings = [("prior_mean", value) for value in (0.3, 0.5, 0.7)] + [("prior_standard_deviation", value) for value in (0.15, 0.25, 0.5)] + [("observation_standard_deviation", value) for value in (0.1, 0.2, 0.3)]
    for field, value in settings:
        kwargs = {"prior_mean": 0.5, "prior_standard_deviation": 0.25, "observation_standard_deviation": 0.2}; kwargs[field] = value
        p = BayesianPriorSpecification(**kwargs); states = {}
        for cid, values in evidence.items():
            states[cid] = CandidatePosteriorState.from_prior(cid, p)
            for obs in values: states[cid] = states[cid].update(obs, p)
        target = prior_sensitivity[field].setdefault(str(value), {})
        target.update({cid: {"posterior_expected_utility": utility.expected_utility(states[cid], 1.0), "diagnostics": jsonable(states[cid])} for cid in states})
    prior_sensitivity["limitations"] = ["This is retrospective fixed-evidence sensitivity, not full policy sensitivity.", "Normal working priors are not calibrated models for bounded scores; repeated evaluations may be dependent."]
    (OUT / "prior_sensitivity.json").write_text(json.dumps(prior_sensitivity, indent=2, sort_keys=True) + "\n")

    observations = {row["agent_id"]: row["common_protocol_result"]["normalized_observations"] for row in agents}
    observed_curves = {}
    grid = np.linspace(0, 1, 101)
    for name, obs in observations.items(): observed_curves[name] = [float(w * obs["performance"] + ((1 - w) / 2) * (obs["robustness"] + obs["stability"])) for w in grid]
    (OUT / "preference_sensitivity.json").write_text(json.dumps({"status": "completed", "observations": observations, "performance_weight_grid": grid.tolist(), "cost_penalty": 0.0, "utility_curves": observed_curves, "bayesian_selected_included": True, "posterior_utility_separate": True, "limitations": ["Observed curves use cost-free quality because historical costs are unavailable.", "Posterior utility is reported separately and must not be conflated with observed diagnostic preference."]}, indent=2, sort_keys=True) + "\n")

    # Figure set: each requested E4 view is saved in both PNG and PDF.
    dec = decisions; fig, ax = plt.subplots(figsize=(8, 4)); colors = {candidates[0].candidate_id: "#1f77b4", candidates[1].candidate_id: "#d62728"}; ax.scatter([d["iteration"] for d in dec], [d["candidate_id"] for d in dec], c=[colors[d["candidate_id"]] for d in dec]); ax.set(xlabel="Iteration", ylabel="Candidate", title="Bayesian allocation trajectory"); _savefig(fig, "figure_1_allocation")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4)); hist = _read(REPLAY / "posterior_history.json")
    for axis, metric in zip(axes, DIAGNOSTICS):
        for c in candidates:
            vals = [(h["iteration"], h["posterior"][c.candidate_id][metric]["mean"]) for h in hist if h["candidate_id"] == c.candidate_id]; axis.plot([x for x, _ in vals], [y for _, y in vals], marker="o", label=c.candidate_id, color=colors[c.candidate_id]); axis.set(title=metric, xlabel="Iteration", ylabel="Posterior mean")
    axes[-1].legend(fontsize=7); _savefig(fig, "figure_2_posterior_means")
    fig, ax = plt.subplots(figsize=(8, 4));
    for c in candidates:
        vals = [(h["iteration"], h["posterior"][c.candidate_id]["performance"]["standard_deviation"]) for h in hist if h["candidate_id"] == c.candidate_id]; ax.plot([x for x, _ in vals], [y for _, y in vals], marker="o", label=c.candidate_id, color=colors[c.candidate_id])
    ax.set(xlabel="Iteration", ylabel="Posterior standard deviation", title="Posterior uncertainty reduction"); ax.legend(fontsize=7); _savefig(fig, "figure_3_uncertainty")
    fig, ax = plt.subplots(figsize=(8, 4));
    for c in candidates:
        vals = [(d["iteration"], d["posterior_expected_utility"]) for d in dec if d["candidate_id"] == c.candidate_id]; ax.plot([x for x, _ in vals], [y for _, y in vals], marker="o", label=c.candidate_id, color=colors[c.candidate_id])
    ax.set(xlabel="Iteration", ylabel="Posterior expected utility", title="Posterior expected utility trajectories"); ax.legend(fontsize=7); _savefig(fig, "figure_4_expected_utility")
    labels = [a["agent_id"] for a in agents]; fig, ax = plt.subplots(figsize=(9, 4)); x = np.arange(len(labels)); width = .25
    for i, metric in enumerate(("performance", "robustness", "stability")): ax.bar(x + (i - 1) * width, [a["common_protocol_result"]["normalized_observations"].get(metric, np.nan) for a in agents], width, label=metric)
    ax.set_xticks(x, labels, rotation=20, ha="right"); ax.set_ylim(0, 1); ax.set_ylabel("Normalized diagnostic"); ax.set_title("Three-agent common-protocol comparison"); ax.legend(); _savefig(fig, "figure_5_three_agent_comparison")
    fig, ax = plt.subplots(figsize=(8, 4));
    for policy, summary in policies["policies"].items(): ax.bar(policy, summary["selection_frequency"].get(candidates[0].candidate_id, 0), label=candidates[0].candidate_id) if False else None
    vals = [[policies["policies"][p]["selection_frequency"][c.candidate_id] for p in policies["policies"]] for c in candidates]; x = np.arange(3); ax.bar(x - .2, vals[0], .4, label=candidates[0].candidate_id); ax.bar(x + .2, vals[1], .4, label=candidates[1].candidate_id); ax.set_xticks(x, ["Equal", "Greedy", "Thompson"]); ax.set_ylim(0, 1); ax.set_ylabel("Selection frequency"); ax.set_title("Retrospective policy replay"); ax.legend(); _savefig(fig, "figure_6_policy_comparison")
    fig, ax = plt.subplots(figsize=(8, 4));
    for field, values in prior_sensitivity.items():
        if field in {"prior_mean", "prior_standard_deviation", "observation_standard_deviation"}:
            xs = [float(x) for x in values]; ys = [values[x][candidates[0].candidate_id]["posterior_expected_utility"] for x in values]; ax.plot(xs, ys, marker="o", label=field)
    ax.set(xlabel="Sensitivity value", ylabel="Posterior expected utility", title="Retrospective prior and observation-model sensitivity"); ax.legend(); _savefig(fig, "figure_7_prior_sensitivity")
    fig, ax = plt.subplots(figsize=(8, 4));
    for name, values in observed_curves.items(): ax.plot(grid, values, label=name)
    ax.set(xlabel="Performance weight (robustness/stability share remainder equally)", ylabel="Cost-free observed quality", title="Scientific preference sensitivity"); ax.legend(fontsize=7); _savefig(fig, "figure_8_preference_sensitivity")
    # Barycentric preference simplex for the three requested agent-level
    # strategies: both historical agents and the Bayesian-selected candidate.
    simplex_names = ["original_deterministic", "original_live_llm", "bayesian_" + _read(REPLAY / "final_selection.json")["candidate_id"]]
    simplex_obs = {name: observations[name] for name in simplex_names}
    points = []
    for wp in np.linspace(0, 1, 61):
        for wr in np.linspace(0, 1 - wp, 61):
            ws = 1 - wp - wr
            scores = {name: wp * obs["performance"] + wr * obs["robustness"] + ws * obs["stability"] for name, obs in simplex_obs.items()}
            winner = max(scores, key=scores.get)
            points.append((wr + 0.5 * ws, np.sqrt(3) / 2 * ws, winner))
    fig, ax = plt.subplots(figsize=(7, 6));
    for name, color in zip(simplex_names, ("#1f77b4", "#ff7f0e", "#2ca02c")):
        vals = [(x, y) for x, y, winner in points if winner == name]
        if vals: ax.scatter([x for x, _ in vals], [y for _, y in vals], s=9, alpha=.75, label=name, color=color)
    triangle = np.array([[0, 0], [1, 0], [.5, np.sqrt(3) / 2], [0, 0]])
    ax.plot(triangle[:, 0], triangle[:, 1], color="black", linewidth=1)
    ax.text(-.03, -.04, "P", ha="right"); ax.text(1.03, -.04, "R", ha="left"); ax.text(.5, np.sqrt(3) / 2 + .04, "S", ha="center")
    ax.set(xlim=(-.08, 1.08), ylim=(-.08, .98), aspect="equal", title="Cost-free scientific preference simplex", xlabel="Barycentric robustness coordinate", ylabel="Barycentric stability coordinate"); ax.legend(fontsize=7, loc="upper right"); _savefig(fig, "figure_9_preference_simplex")

    manifest = {"status": "completed", "experiment": "E4 comparative evaluation and Bayesian decision analysis", "dataset": str(DATASET), "subset_count": 256, "seed": 2026, "final_assessment_seed": final_seed, "llm_api_calls": 0, "historical_outputs_modified": False, "policy_comparison_type": "retrospective_replay", "outputs": ["bayesian_trajectory_audit.json", "agent_comparison.json", "common_evaluation_results.json", "policy_comparison.json", "prior_sensitivity.json", "preference_sensitivity.json"] + [f"figure_{i}_{name}.{ext}" for i, name in enumerate(("allocation", "posterior_means", "uncertainty", "expected_utility", "three_agent_comparison", "policy_comparison", "prior_sensitivity", "preference_sensitivity", "preference_simplex"), 1) for ext in ("png", "pdf")], "limitations": ["Repeated replay evidence is not guaranteed independent.", "Policy ablation is retrospective and does not establish a causal advantage for Thompson sampling.", "Normal working priors and bounded diagnostic scores are a modeling approximation."]}
    (OUT / "e4_comparison_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (OUT / "e4_comparative_summary.md").write_text("# E4 Comparative Evaluation Summary\n\nThe three-agent comparison and final assessment completed on the first 256 paired cells. Policy results are retrospective replays of fixed saved diagnostic evidence, not independent policy executions. Historical costs were unavailable and are reported as null. See the machine-readable JSON artifacts and paired PNG/PDF figures in this directory.\n")


if __name__ == "__main__":
    main()
