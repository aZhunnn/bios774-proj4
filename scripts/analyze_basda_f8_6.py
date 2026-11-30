"""Final aggregate analysis of saved BASDA live comparative artifacts.

Read-only with respect to experimental artifacts: this script never invokes a
provider or scientific evaluator. It creates a new F8.6 analysis directory.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/basda_f8_6_final_comparison"
SEEDS = [20261129, 20261229, 20261329, 20261429, 20261529]
LABELS = {
    "A1_deterministic": "A1 Deterministic",
    "A2_conventional_llm": "A2 Conventional LLM",
    "A3_independent_bayesian": "A3 Independent Bayesian",
    "A4_structured_bayesian": "A4 Structured Bayesian",
    "A5_full_basda": "A5 Full BASDA",
}
AGENTS = list(LABELS)


def read(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def root_for(rep: int) -> Path:
    return ROOT / ("outputs/basda_f8_4_live_r00_v2" if rep == 0 else f"outputs/basda_f8_4_live_r0{rep}")


def a5_root(rep: int) -> Path:
    return ROOT / "outputs/basda_f8_4_live_r00_a5_completion" if rep == 0 else root_for(rep)


def policies(path: Path):
    value = read(path / "paired_replicate_results.json")
    return {p["agent"]: p for p in (value if isinstance(value, list) else [value])}


def reference(path: Path):
    values = read(path / "reference_benchmark.json")
    optimum, item = max(values.items(), key=lambda x: x[1]["quality"])
    return values, optimum, item["quality"]


def checkpoint_rows(rep: int, agent: str, p: dict, optimum_quality: float):
    rows = []
    for c in p.get("budget_checkpoints") or []:
        quality = c.get("reference_quality")
        regret = c.get("simple_regret")
        rows.append({
            "replicate": f"R{rep:02d}", "seed": SEEDS[rep], "agent": agent,
            "cost": c.get("cost"), "recommendation": c.get("recommendation"),
            "reference_quality": quality, "simple_regret": regret,
            "provenance": c.get("provenance"), "reference_optimum_quality": optimum_quality,
        })
    return rows


def timing_and_accounting(p: dict):
    scientific = sum(float(d.get("runtime_seconds", 0.0)) for d in p.get("decisions", [])) if p.get("decisions") else None
    acquisition = sum(float(a.get("acquisition_runtime_seconds", 0.0)) for a in p.get("acquisition_history", [])) if p.get("acquisition_history") else None
    llm = p.get("llm") or {}
    acc = llm.get("accounting") or {}
    fb_acc = llm.get("feedback_accounting") or {}
    request_records = acc.get("request_records") or []
    feedback_records = p.get("feedback") or []
    feedback_meta = [(r.get("transport") or {}).get("transport_metadata") or {} for r in feedback_records]
    input_tokens = sum((r.get("input_tokens") or (r.get("transport_metadata") or {}).get("input_tokens") or 0) for r in request_records)
    output_tokens = sum((r.get("output_tokens") or (r.get("transport_metadata") or {}).get("output_tokens") or 0) for r in request_records)
    input_tokens += sum(m.get("input_tokens", 0) or 0 for m in feedback_meta)
    output_tokens += sum(m.get("output_tokens", 0) or 0 for m in feedback_meta)
    llm_latency = sum((r.get("transport") or {}).get("runtime_seconds", 0.0) or 0.0 for r in feedback_records) or None
    requests = (acc.get("api_requests_attempted") or 0) + (fb_acc.get("api_requests_attempted") or 0)
    failures = (acc.get("api_failures") or 0) + (fb_acc.get("api_failures") or 0)
    retries = sum(1 for r in request_records if r.get("attempt", 0) > 0) + sum(
        max(0, int((r.get("transport") or {}).get("attempts", 1)) - 1) for r in feedback_records
    )
    valid = (acc.get("valid_scientific_responses") or 0) + (fb_acc.get("valid_scientific_responses") or 0)
    return {
        "scientific_runtime_seconds": scientific, "bayesian_acquisition_runtime_seconds": acquisition,
        "llm_latency_seconds": llm_latency, "total_wall_clock_seconds": None,
        "input_tokens": input_tokens or None, "output_tokens": output_tokens or None,
        "provider_requests": requests, "correction_retries": retries,
        "invalid_provider_responses": failures, "validated_decisions": valid,
        "scientific_execution_failures": sum(len(d.get("failures") or []) for d in p.get("executor_history", [])),
    }


def summarize(rep: int, agent: str, p: dict, optimum: str, optimum_quality: float, refs: dict):
    cps = p.get("budget_checkpoints") or []
    regrets = [c["simple_regret"] for c in cps if c.get("simple_regret") is not None]
    adaptive = [c["simple_regret"] for c in cps if c.get("cost", 0) >= 4 and c.get("simple_regret") is not None]
    final = cps[-1] if cps else {}
    near = [c for c in cps if c.get("simple_regret") is not None and c["simple_regret"] <= 0.01]
    optimal = [c for c in cps if c.get("simple_regret") == 0.0]
    decisions = [d.get("candidate_id") for d in p.get("decisions", [])]
    metrics = timing_and_accounting(p)
    return {
        "replicate": f"R{rep:02d}", "seed": SEEDS[rep], "agent": agent,
        "action_sequence": " -> ".join(decisions),
        "final_recommendation": final.get("recommendation"),
        "reference_optimal_configuration": optimum,
        "reference_optimal_quality": optimum_quality,
        "final_reference_quality": final.get("reference_quality"),
        "final_regret": final.get("simple_regret"),
        "mean_adaptive_regret": statistics.mean(adaptive) if adaptive else None,
        "first_optimum_evaluation_cost": next((i + 1 for i, d in enumerate(decisions) if d == optimum), None),
        "first_optimum_recommendation_cost": optimal[0].get("cost") if optimal else "never reached",
        "first_near_optimal_recommendation_cost": near[0].get("cost") if near else "never reached",
        "scientific_cost": p.get("scientific_cost"),
        **metrics,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean_sd_range(values):
    values = [v for v in values if v is not None]
    if not values:
        return {"mean": None, "sd": None, "median": None, "range_min": None, "range_max": None}
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
            "median": statistics.median(values), "range_min": min(values), "range_max": max(values)}


def paired(rows_by_key, left, right):
    diffs = []
    relative = []
    for rep in range(5):
        a = rows_by_key[(rep, left)]["mean_adaptive_regret"]
        b = rows_by_key[(rep, right)]["mean_adaptive_regret"]
        if a is not None and b is not None:
            diffs.append(a - b)
            relative.append((a - b) / a if a != 0 else None)
    wins = sum(x > 0 for x in diffs)
    ties = sum(x == 0 for x in diffs)
    losses = sum(x < 0 for x in diffs)
    stats = mean_sd_range(diffs)
    return {"comparison": f"{left} minus {right}", "individual_differences": diffs,
            "relative_reductions_when_left_nonzero": relative,
            "mean_relative_reduction_when_defined": statistics.mean([x for x in relative if x is not None]) if any(x is not None for x in relative) else None,
            **stats, "win_tie_loss": f"{wins}/{ties}/{losses}"}


def make_figures(checkpoints, summaries, paired_rows, mechanism):
    figdir = OUT / "figures"
    figdir.mkdir(exist_ok=True)
    colors = {a: c for a, c in zip(AGENTS, ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756"])}
    labels = [LABELS[a] for a in AGENTS]

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for agent in AGENTS:
        vals = []
        for cost in range(3, 9):
            x = [r["simple_regret"] for r in checkpoints if r["agent"] == agent and r["cost"] == cost]
            vals.append(float(np.mean(x)) if x else np.nan)
        ax.plot(range(3, 9), vals, marker="o", label=LABELS[agent], color=colors[agent], linewidth=2 if agent in ("A4_structured_bayesian", "A5_full_basda") else 1.4)
    ax.set(xlabel="Cumulative scientific cost", ylabel="Mean simple regret", title="Sequential decision quality across five paired replicates")
    ax.grid(alpha=.25); ax.legend(fontsize=8, ncol=2); fig.tight_layout()
    fig.savefig(figdir / "figure1_sequential_decision_quality.pdf"); fig.savefig(figdir / "figure1_sequential_decision_quality.png", dpi=220); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, left, right, title in [(axes[0], "A2_conventional_llm", "A5_full_basda", "A2 vs A5"), (axes[1], "A3_independent_bayesian", "A4_structured_bayesian", "A3 vs A4")]:
        for rep in range(5):
            s1 = next(s for s in summaries if s["replicate"] == f"R{rep:02d}" and s["agent"] == left)
            s2 = next(s for s in summaries if s["replicate"] == f"R{rep:02d}" and s["agent"] == right)
            ax.plot([0, 1], [s1["mean_adaptive_regret"], s2["mean_adaptive_regret"]], color="#999999", alpha=.7)
            ax.scatter([0, 1], [s1["mean_adaptive_regret"], s2["mean_adaptive_regret"]], s=35)
        ax.set_xticks([0, 1], [LABELS[left].split()[1], LABELS[right].split()[1]])
        ax.set_title(title); ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Mean adaptive regret (costs 4–8)"); fig.suptitle("Paired replicate comparisons", y=.98); fig.tight_layout(rect=[0, 0, 1, .94])
    fig.savefig(figdir / "figure2_paired_comparisons.pdf"); fig.savefig(figdir / "figure2_paired_comparisons.png", dpi=220); plt.close(fig)

    rep = 1
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for yi, agent in enumerate(AGENTS):
        p = policies(root_for(rep) if agent != "A5_full_basda" else a5_root(rep))[agent]
        actions = [d["candidate_id"] for d in p.get("decisions", [])]
        for xi, action in enumerate(actions):
            modality = "RNA" if action.startswith("rna") else "ATAC" if action.startswith("atac") else "Joint"
            marker = {"RNA": "o", "ATAC": "s", "Joint": "D"}[modality]
            color = {"RNA": "#4C78A8", "ATAC": "#F58518", "Joint": "#54A24B"}[modality]
            ax.scatter(xi + 1, yi, marker=marker, color=color, s=65)
            ax.text(xi + 1, yi + .18, action.replace("_", "\n"), ha="center", va="bottom", fontsize=6)
    ax.set(yticks=range(len(AGENTS)), yticklabels=[LABELS[a] for a in AGENTS], xlabel="Evaluation order (first 3 shared; last 5 adaptive)", title="Scientific action-selection behavior, representative R01")
    ax.axvline(3.5, color="black", linestyle="--", alpha=.5); ax.text(3.55, len(AGENTS)-.4, "adaptive", fontsize=8); ax.grid(axis="x", alpha=.2); fig.tight_layout()
    fig.savefig(figdir / "figure3_action_selection.pdf"); fig.savefig(figdir / "figure3_action_selection.png", dpi=220); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    actions = [v["action_id"].replace("full_", "") for v in mechanism["acquisition_values"]]
    evsi = [v["evsi"] for v in mechanism["acquisition_values"]]
    axes[0].barh(actions, evsi, color="#B279A2"); axes[0].axvline(0, color="black", linewidth=.8); axes[0].set_title("R01 A4 first adaptive EVSI"); axes[0].set_xlabel("EVSI / net value")
    means = np.array(mechanism["posterior_expected_quality"])
    uncertainties = np.array(mechanism["posterior_uncertainty"])[: len(means)]
    axes[1].plot(range(len(means)), means, label="posterior mean")
    axes[1].fill_between(range(len(means)), means - uncertainties, means + uncertainties, alpha=.25)
    axes[1].set_title("Posterior expected quality ± uncertainty"); axes[1].set_xlabel("Persisted diagnostic index"); axes[1].set_ylabel("Quality")
    fig.tight_layout(); fig.savefig(figdir / "figure4_bayesian_mechanism.pdf"); fig.savefig(figdir / "figure4_bayesian_mechanism.png", dpi=220); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    components = ["scientific_runtime_seconds", "bayesian_acquisition_runtime_seconds", "llm_latency_seconds"]
    names = ["Scientific evaluation", "Bayesian acquisition", "LLM latency"]
    for i, agent in enumerate(AGENTS):
        vals = [np.mean([s[c] for s in summaries if s["agent"] == agent and s[c] is not None]) if any(s[c] is not None for s in summaries if s["agent"] == agent) else np.nan for c in components]
        ax.bar(np.arange(3) + (i - 2) * .14, vals, width=.13, label=LABELS[agent])
    ax.set_xticks(range(3), names); ax.set_ylabel("Mean recorded seconds"); ax.set_title("Recorded computational overhead (missing values omitted)"); ax.legend(fontsize=7, ncol=2); fig.tight_layout()
    fig.savefig(figdir / "figure5_computational_overhead.pdf"); fig.savefig(figdir / "figure5_computational_overhead.png", dpi=220); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_checkpoints, all_summaries, integrity = [], [], {"replicates": [], "all_25_trajectories_complete": True}
    for rep, seed in enumerate(SEEDS):
        original_root = root_for(rep)
        recovery_root = a5_root(rep)
        manifest = read(original_root / "comparison_manifest.json")
        protocol = read(original_root / "live_protocol_manifest.json")
        ps = policies(recovery_root if rep == 0 else original_root)
        refs, optimum, optimum_quality = reference(recovery_root if rep == 0 else original_root)
        original_ps = policies(original_root)
        checks = {"seed": manifest.get("seed") == seed, "status": manifest.get("status") == "completed_real_data_live_llm", "strategy_space": True, "initial_evidence": True, "budget": True, "all_agents_complete": True, "a2_live_valid": True, "a5_live_valid": True, "no_final_reference_leakage": bool(manifest.get("final_assessment_leakage_check", {}).get("final_outcomes_withheld_during_policy_runs"))}
        counts = {}
        for agent in AGENTS:
            source = ps if agent == "A5_full_basda" and rep == 0 else original_ps if agent != "A5_full_basda" and rep == 0 else ps
            p = source.get(agent)
            counts[agent] = len(p.get("decisions", [])) if p else 0
            checks["all_agents_complete"] &= bool(p and len(p.get("decisions", [])) == 8 and len(p.get("budget_checkpoints", [])) == 6)
            if agent == "A2_conventional_llm":
                acc = (p.get("llm") or {}).get("accounting") or {}
                checks["a2_live_valid"] &= acc.get("api_requests_attempted") == 5 and acc.get("valid_scientific_responses") == 5
            if agent == "A5_full_basda":
                acc = (p.get("llm") or {}).get("feedback_accounting") or {}
                checks["a5_live_valid"] &= acc.get("api_responses_received") >= 5 and acc.get("valid_scientific_responses") == 5
            all_checkpoints.extend(checkpoint_rows(rep, agent, p, optimum_quality))
            all_summaries.append(summarize(rep, agent, p, optimum, optimum_quality, refs))
        protocol_space = protocol.get("strategy_space")
        checks["strategy_space"] = protocol_space == read(a5_root(rep) / "live_protocol_manifest.json").get("strategy_space")
        checks["initial_evidence"] = protocol.get("shared_initial_evaluations") == read(a5_root(rep) / "live_protocol_manifest.json").get("shared_initial_evaluations")
        checks["budget"] = protocol.get("budget_full_evaluations") == 8
        integrity["all_25_trajectories_complete"] &= all(checks.values())
        integrity["replicates"].append({"replicate": f"R{rep:02d}", "seed": seed, "checks": checks, "decision_counts": counts, "reported_live_calls": read(original_root / "api_accounting.json").get("live_calls")})

    # R00 provenance and exact-comparability exception.
    r00_original_cal = read(root_for(0) / "live_protocol_manifest.json").get("cost_specification")
    r00_recovery_cal = read(a5_root(0) / "live_protocol_manifest.json").get("cost_specification")
    integrity["r00_provenance"] = {"a5_separate_technical_recovery": True, "not_counted_as_independent_replicate": True, "original_a2_raw_artifact_collision": True, "raw_responses_reconstructed": False, "exact_a1_a4_a5_calibration_match": r00_original_cal == r00_recovery_cal, "original_calibration_costs": r00_original_cal, "recovery_calibration_costs": r00_recovery_cal}
    integrity["reported_live_calls"] = [10, 10, 10, 10, 11]
    integrity["call_count_reconciliation"] = {"R00": "original A2=5 plus separate recovered A5=5; original top-level counter alone was 5", "R01": "A2=5 + A5=5", "R02": "A2=5 + A5=5", "R03": "A2=5 + A5=5", "R04": "A2=5 + A5=5 + one A5 schema-correction retry"}
    integrity["r04_extra_call"] = {"category": "schema", "error": "Unexpected feedback fields: scientific_rationale_scope", "policy": "A5_full_basda", "valid_responses": 5, "provider_requests": 6}
    write_json(OUT / "experimental_integrity_audit.json", integrity)

    write_csv(OUT / "replicate_level_results.csv", all_summaries)
    write_csv(OUT / "checkpoint_results.csv", all_checkpoints)
    by_agent = []
    for agent in AGENTS:
        ss = [s for s in all_summaries if s["agent"] == agent]
        def avg(k):
            x = [s[k] for s in ss if isinstance(s[k], (int, float))]
            return statistics.mean(x) if x else None
        final_recs = [s["final_regret"] for s in ss]
        by_agent.append({"agent": agent, "mean_adaptive_regret": avg("mean_adaptive_regret"), "sd_adaptive_regret": statistics.stdev([s["mean_adaptive_regret"] for s in ss]) if len(ss) > 1 else 0.0, "median_adaptive_regret": statistics.median([s["mean_adaptive_regret"] for s in ss]), "adaptive_regret_range": f"{min(s['mean_adaptive_regret'] for s in ss):.12g}–{max(s['mean_adaptive_regret'] for s in ss):.12g}", "mean_final_regret": avg("final_regret"), "mean_final_reference_quality": avg("final_reference_quality"), "optimal_final_recommendations_out_of_5": sum(s["final_regret"] == 0 for s in ss), "near_optimal_final_recommendations_out_of_5": sum(s["final_regret"] is not None and s["final_regret"] <= .01 for s in ss), "replicates_reaching_optimum_before_budget": sum(s["first_optimum_recommendation_cost"] != "never reached" and s["first_optimum_recommendation_cost"] < 8 for s in ss), "mean_scientific_cost": avg("scientific_cost"), "total_provider_requests": sum(s["provider_requests"] for s in ss)})
    write_csv(OUT / "aggregate_agent_results.csv", by_agent)
    by_key = {(int(s["replicate"][1:]), s["agent"]): s for s in all_summaries}
    pair_defs = [("A2_conventional_llm", "A5_full_basda"), ("A2_conventional_llm", "A4_structured_bayesian"), ("A3_independent_bayesian", "A4_structured_bayesian"), ("A1_deterministic", "A4_structured_bayesian"), ("A4_structured_bayesian", "A5_full_basda")]
    pair_rows = [paired(by_key, *x) for x in pair_defs]
    write_csv(OUT / "paired_comparisons.csv", [{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in row.items()} for row in pair_rows])
    overhead = [{"replicate": s["replicate"], "agent": s["agent"], **{k: s[k] for k in ["scientific_runtime_seconds", "bayesian_acquisition_runtime_seconds", "llm_latency_seconds", "total_wall_clock_seconds", "input_tokens", "output_tokens", "provider_requests", "correction_retries", "invalid_provider_responses", "validated_decisions", "scientific_execution_failures"]}} for s in all_summaries]
    write_csv(OUT / "computational_overhead.csv", overhead)

    # Prespecified mechanism replicate: first complete replicate with A3/A4 diagnostics, R01.
    r01 = policies(root_for(1))
    mech = r01["A4_structured_bayesian"]["acquisition_history"][0]
    write_json(OUT / "bayesian_mechanism_audit.json", {"representative_replicate": "R01", "selection_rule": "first complete replicate with A3/A4 acquisition diagnostics", "initial_observed_evidence": {"rna_8_3": r01["A4_structured_bayesian"]["decisions"][0]["observation"], "atac_8_3": r01["A4_structured_bayesian"]["decisions"][1]["observation"], "joint_8_3": r01["A4_structured_bayesian"]["decisions"][2]["observation"]}, "a3_first_selection": r01["A3_independent_bayesian"]["acquisition_history"][0], "a4_first_selection": mech, "interpretation": "Structured covariance shares information across related configuration diagnostics; in R01 it assigns nonzero EVSI and selects atac_16_4, while independent modeling records zero EVSI and selects rna_8_4. This is a methodological mechanism observation, not a significance claim."})

    # Actual saved A2/A5 live reasoning, with no reconstruction.
    reasoning = []
    for rep in range(5):
        src = root_for(rep)
        ps_original = policies(src)
        ps_recovered = policies(a5_root(rep) if rep == 0 else src)
        for agent in ["A2_conventional_llm", "A5_full_basda"]:
            ps = ps_original if agent == "A2_conventional_llm" else ps_recovered
            p = ps[agent]
            if agent == "A2_conventional_llm":
                for r in (p.get("llm") or {}).get("records", []):
                    reasoning.append({"replicate": f"R{rep:02d}", "agent": agent, "opportunity": r.get("opportunity"), "target_action": (r.get("response") or {}).get("target_action_id"), "rationale": (r.get("response") or {}).get("scientific_rationale"), "supporting_evidence_ids": (r.get("response") or {}).get("supporting_evidence_ids"), "validation": r.get("validation")})
            else:
                for i, r in enumerate(p.get("feedback") or [], 1):
                    pr = r.get("proposal") or {}; reasoning.append({"replicate": f"R{rep:02d}", "agent": agent, "opportunity": i, "target_action": None, "rationale": pr.get("scientific_rationale"), "supporting_evidence_ids": pr.get("supporting_evidence_ids"), "validation": r.get("validation"), "actual_evsi_action": p.get("acquisition_history", [])[i-1].get("selected_action") if i <= len(p.get("acquisition_history", [])) else None})
    write_json(OUT / "llm_decision_audit.json", reasoning)

    # A4/A5 ablation.
    ablation = []
    for rep in range(5):
        src = root_for(rep)
        original_ps = policies(src)
        recovered_ps = policies(a5_root(rep) if rep == 0 else src)
        a4, a5 = original_ps["A4_structured_bayesian"], recovered_ps["A5_full_basda"]
        ablation.append({"replicate": f"R{rep:02d}", "actions_identical": [d["candidate_id"] for d in a4.get("decisions", [])] == [d["candidate_id"] for d in a5.get("decisions", [])], "recommendations_identical": [c.get("recommendation") for c in a4.get("budget_checkpoints", [])] == [c.get("recommendation") for c in a5.get("budget_checkpoints", [])], "regrets_identical": [c.get("simple_regret") for c in a4.get("budget_checkpoints", [])] == [c.get("simple_regret") for c in a5.get("budget_checkpoints", [])], "scientific_costs": [a4.get("scientific_cost"), a5.get("scientific_cost")], "scientific_runtime_seconds": [timing_and_accounting(a4)["scientific_runtime_seconds"], timing_and_accounting(a5)["scientific_runtime_seconds"]], "acquisition_runtime_seconds": [timing_and_accounting(a4)["bayesian_acquisition_runtime_seconds"], timing_and_accounting(a5)["bayesian_acquisition_runtime_seconds"]]})
    write_json(OUT / "a4_a5_ablation.json", {"replicates": ablation, "all_scientific_trajectories_identical": all(x["actions_identical"] and x["recommendations_identical"] and x["regrets_identical"] for x in ablation), "conclusion": "Advisory LLM feedback did not improve numerical allocation performance in this fixed-space experiment."})

    make_figures(all_checkpoints, all_summaries, pair_rows, mech)

    # Human-readable report.
    agg_lines = ["# F8.6 Final Aggregate Comparison\n", "## Integrity\n", f"All 25 trajectories completed: **{integrity['all_25_trajectories_complete']}**. Reported live calls were 10, 10, 10, 10, and 11. R00 A5 was a separate technical recovery and was not counted as an independent replicate. The original R00 A2 raw-artifact collision is irrecoverable and no raw responses were reconstructed. R00 exact A1–A4/A5 calibration comparability: **{integrity['r00_provenance']['exact_a1_a4_a5_calibration_match']}**.\n", "## Aggregate outcomes\n", "| Agent | Mean adaptive regret | Mean final regret | Mean final quality | Optimal final | Near-optimal final | Provider requests |\n|---|---:|---:|---:|---:|---:|---:|\n"]
    for r in by_agent:
        agg_lines.append(f"| {LABELS[r['agent']]} | {r['mean_adaptive_regret']:.6f} | {r['mean_final_regret']:.6f} | {r['mean_final_reference_quality']:.6f} | {r['optimal_final_recommendations_out_of_5']}/5 | {r['near_optimal_final_recommendations_out_of_5']}/5 | {r['total_provider_requests']} |\n")
    agg_lines += ["\n## Paired differences\n", "Positive values mean the first agent had higher regret than the second.\n", "| Comparison | Mean | SD | Range | Win/tie/loss |\n|---|---:|---:|---|---|\n"]
    for r in pair_rows:
        agg_lines.append(f"| {r['comparison']} | {r['mean']:.6f} | {r['sd']:.6f} | {r['range_min']:.6f}–{r['range_max']:.6f} | {r['win_tie_loss']} |\n")
    agg_lines += ["\n## Findings\n", "- **RQ1:** BASDA (A5) was numerically identical to A4 in every replicate. It cannot be claimed to improve allocation over the structured Bayesian baseline. Against A2, the result is descriptive paired evidence only; the five replicates are repeated subsets of one biological dataset, not independent biological samples.\n", "- **RQ2:** Structured information sharing changed acquisition behavior in the recorded R01 diagnostic: A4 assigned nonzero EVSI and selected `atac_16_4`, whereas A3 recorded zero EVSI and selected `rna_8_4`. Aggregate superiority is not established by five repeated computational replicates.\n", "- **RQ3:** A5 supplied live scientific interpretations and uncertainty investigations, but feedback was advisory and did not change the strategy space, posterior, or selected action. Its demonstrated contribution is qualitative interpretation, not improved numerical allocation.\n", "- **RQ4:** A2/A5 consumed provider requests and tokens; A5 also added LLM latency on top of Bayesian and scientific computation. Total wall-clock time and A2 latency were not recorded and are reported unavailable. R04 used one additional bounded A5 request to correct a schema error.\n", "\nNo significance tests or claims of general superiority were made.\n"]
    (OUT / "final_comparison_summary.md").write_text("".join(agg_lines))
    (OUT / "report_ready_results.md").write_text("".join(agg_lines) + "\nFiles: `experimental_integrity_audit.json`, `replicate_level_results.csv`, `checkpoint_results.csv`, `aggregate_agent_results.csv`, `paired_comparisons.csv`, `computational_overhead.csv`, `llm_decision_audit.json`, `bayesian_mechanism_audit.json`, and `figures/`.\n")
    print(json.dumps({"output_dir": str(OUT), "all_25_trajectories_complete": integrity["all_25_trajectories_complete"], "reported_live_calls": integrity["reported_live_calls"]}, indent=2))


if __name__ == "__main__":
    main()
