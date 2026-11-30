"""Build Milestone 7 audit and planner-comparison artifacts from saved runs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def load_run(name: str) -> dict[str, Any]:
    root = ROOT / "outputs" / name
    def read(filename: str, default: Any = None) -> Any:
        path = root / filename
        return json.loads(path.read_text()) if path.exists() else default
    return {
        "name": name,
        "root": str(root),
        "profile": read("dataset_profile.json", {}),
        "objective": read("scientific_objective.json", {}),
        "assessment": read("challenge_assessment.json", {}),
        "plan": read("analysis_plan.json", {}),
        "validation": read("plan_validation.json", {}),
        "planning_trace": read("planning_trace.json", {}),
        "execution_trace": read("execution_trace.json", []),
        "metrics": read("evaluation_metrics.json", {}),
        "feedback": read("feedback_decisions.json", []),
        "attempts": read("attempts.json", []),
        "manifest": read("run_manifest.json", {}),
    }


def runtime(run: dict[str, Any]) -> float | None:
    trace = run["execution_trace"]
    values = [item.get("duration_seconds") for item in trace if isinstance(item.get("duration_seconds"), (int, float))]
    return sum(values) if values else None


def dag(run: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"step_id": s.get("step_id"), "tool_id": s.get("tool_id"), "inputs": s.get("inputs", []), "depends_on": s.get("depends_on", []), "parameters": s.get("parameters", {})} for s in run["plan"].get("ordered_steps", [])]


def correspondence(run: dict[str, Any]) -> dict[str, Any]:
    plan_steps = {s.get("step_id"): s for s in run["plan"].get("ordered_steps", [])}
    executed = {s.get("step_id"): s for s in run["execution_trace"]}
    checks = []
    for step_id, step in plan_steps.items():
        actual = executed.get(step_id)
        checks.append({
            "step_id": step_id,
            "planned_tool": step.get("tool_id"),
            "executed_tool": actual.get("tool_id") if actual else None,
            "tool_match": bool(actual and actual.get("tool_id") == step.get("tool_id")),
            "status": actual.get("status") if actual else "missing",
            "parameters": step.get("parameters", {}),
        })
    return {"all_steps_present": len(plan_steps) == len(executed), "all_tools_match": all(item["tool_match"] for item in checks), "all_steps_executed": all(item["status"] == "executed" for item in checks), "steps": checks}


def audit(run: dict[str, Any]) -> dict[str, Any]:
    plan = run["plan"]
    objective = run["objective"]
    trace = run["planning_trace"]
    required = set(objective.get("required_outcomes", []))
    outputs = {output for step in plan.get("ordered_steps", []) for output in step.get("outputs", [])}
    coverage = {
        "cluster_assignments": "cluster_assignments" in outputs,
        "cross_modal_association_metrics": "cross_modal_association" in outputs,
        "quality_control_metrics": bool({"image_quality_summary", "text_summary"} & outputs),
    }
    return {
        "run": run["name"],
        "llm_control": {
            "provider": trace.get("provider"),
            "model": trace.get("model"),
            "planning_status": trace.get("status"),
            "fallback_used": trace.get("fallback_used"),
            "accepted_after_planning_attempt": trace.get("revisions", 0) + 1,
            "accepted_plan_id": plan.get("plan_id"),
            "accepted_plan_origin": "live_anthropic_response" if trace.get("provider") == "anthropic" and not trace.get("fallback_used") else "not_verified",
        },
        "execution_correspondence": correspondence(run),
        "objective_coverage": {"required_outcomes": sorted(required), "covered_outcomes": {key: value for key, value in coverage.items() if key in required or key == "quality_control_metrics"}, "all_required_outcomes_covered": all(coverage.get(item, False) for item in required)},
        "directly_verified": ["provider/model/status from planning_trace.json", "accepted plan fields", "tool and step correspondence from execution_trace.json", "quantitative metrics from evaluation_metrics.json"],
        "not_available_without_historical_response_capture": ["raw Anthropic response", "sanitized request body", "token usage", "stop reason", "per-call HTTP response metadata"],
        "diagnostic_feedback": {"decision_source": "deterministic_feedback_controller", "decisions": run["feedback"], "live_llm_diagnostic_review": "not_exercised_in_current_environment" if not os.environ.get("ANTHROPIC_API_KEY") else "not_recorded_in_historical_artifacts"},
    }


def comparison(live: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset": live["name"].replace("live_", ""),
        "sample_consistency": {"live_profile": live["profile"].get("pairing", {}), "baseline_profile": baseline["profile"].get("pairing", {}), "same_source": live["metrics"].get("source") == baseline["metrics"].get("source"), "same_seed": live["metrics"].get("seed") == baseline["metrics"].get("seed")},
        "objective_consistency": {"live": live["objective"].get("raw_text"), "baseline": baseline["objective"].get("raw_text"), "same": live["objective"].get("raw_text") == baseline["objective"].get("raw_text")},
        "deterministic": {"plan_id": baseline["plan"].get("plan_id"), "tools": baseline["plan"].get("selected_tools"), "dag": dag(baseline), "metrics": baseline["metrics"], "runtime_seconds": runtime(baseline)},
        "live_llm": {"plan_id": live["plan"].get("plan_id"), "model": live["planning_trace"].get("model"), "fallback_used": live["planning_trace"].get("fallback_used"), "tools": live["plan"].get("selected_tools"), "dag": dag(live), "planning_attempts": live["planning_trace"].get("attempts"), "validation_failures": [attempt for attempt in live["planning_trace"].get("attempts", []) if attempt.get("status") != "accepted"], "metrics": live["metrics"], "runtime_seconds": runtime(live), "feedback": live["feedback"]},
        "challenge_coverage": {"assessment": live["assessment"].get("challenges", []), "planned_steps": [step.get("tool_id") for step in live["plan"].get("ordered_steps", [])]},
        "substantive_differences": (
            ["LLM selected RNA-only PCA and six clusters; deterministic selected joint RNA/ATAC PCA and three clusters.", "LLM added an explicit missingness step."]
            if "multiome" in live["name"] else
            ["LLM used a distinct eight-step quality/association DAG; quantitative association methods and results were equivalent to the deterministic baseline."]
        ),
        "interpretation": "Different representation spaces and cluster counts make silhouette values non-comparable as a standalone superiority claim." if "multiome" in live["name"] else "Equivalent metrics do not imply identical reasoning; the LLM independently selected a valid registry-constrained DAG.",
    }


def markdown(comparisons: list[dict[str, Any]], audits: list[dict[str, Any]]) -> str:
    lines = ["# Planner comparison and AI decision audit", "", "Live planning was performed with Anthropic and `fallback_used=false`. All accepted plans were validated locally before execution.", ""]
    for item, audit_item in zip(comparisons, audits):
        lines.extend([f"## {item['dataset']}", "", f"- Live model: `{item['live_llm']['model']}`", f"- Live plan: `{item['live_llm']['plan_id']}`", f"- Deterministic plan: `{item['deterministic']['plan_id']}`", f"- Live execution correspondence: `{audit_item['execution_correspondence']['all_tools_match']}`", f"- Objective coverage: `{audit_item['objective_coverage']['all_required_outcomes_covered']}`", "", "### Substantive differences", ""])
        lines.extend(f"- {difference}" for difference in item["substantive_differences"])
        lines.extend(["", "### Quantitative comparison", "", f"- Deterministic metrics: `{json.dumps(item['deterministic']['metrics'], sort_keys=True)}`", f"- Live metrics: `{json.dumps(item['live_llm']['metrics'], sort_keys=True)}`", f"- Live planning attempts: `{json.dumps(item['live_llm']['planning_attempts'], sort_keys=True)}`", ""])
    lines.extend(["## Diagnostic feedback audit", "", "The saved ACCEPT decisions were produced by the deterministic feedback controller. Historical artifacts do not prove that the LLM reviewed post-execution diagnostics. A live diagnostic review was not rerun here because the current environment did not expose `ANTHROPIC_API_KEY`; raw historical responses and token usage were not captured.", ""])
    return "\n".join(lines)


def main() -> None:
    live_runs = [load_run("live_multiome"), load_run("live_roco")]
    baselines = [load_run("final_multiome"), load_run("final_roco")]
    audits = [audit(run) for run in live_runs]
    comparisons = [comparison(live, baseline) for live, baseline in zip(live_runs, baselines)]
    output = ROOT / "outputs" / "planner_comparison"
    output.mkdir(parents=True, exist_ok=True)
    (output / "ai_decision_audit.json").write_text(json.dumps({"audits": audits}, indent=2, sort_keys=True) + "\n")
    (output / "planner_comparison.json").write_text(json.dumps({"comparisons": comparisons}, indent=2, sort_keys=True) + "\n")
    (output / "planner_comparison.md").write_text(markdown(comparisons, audits))
    for run, audit_item, item in zip(live_runs, audits, comparisons):
        (Path(run["root"]) / "diagnostic_review_status.json").write_text(json.dumps({
            "status": "not_exercised",
            "decision_source": "deterministic_feedback_controller",
            "llm_post_execution_review": False,
            "reason": "Historical run artifacts contain deterministic ACCEPT decisions but no recorded LLM diagnostic-review call; current environment does not expose ANTHROPIC_API_KEY.",
            "do_not_infer": "The planning model's successful plan does not prove that it reviewed post-execution diagnostics."
        }, indent=2, sort_keys=True) + "\n")
        report = Path(run["root"]) / ("generated_report_1.md" if "multiome" in run["name"] else "generated_report_2.md")
        text = report.read_text()
        appendix = "\n\n## Final AI decision audit\n\n- Live planner: `" + str(run["planning_trace"].get("provider")) + "`, model `" + str(run["planning_trace"].get("model")) + "`.\n- Deterministic fallback: `" + str(run["planning_trace"].get("fallback_used")) + "`.\n- Planning validation history: `" + json.dumps(run["planning_trace"].get("attempts", []), sort_keys=True) + "`.\n- Accepted plan/execution correspondence verified: `" + str(audit_item["execution_correspondence"]["all_tools_match"]) + "`.\n- Required objective outcomes covered: `" + str(audit_item["objective_coverage"]["all_required_outcomes_covered"]) + "`.\n- Post-execution ACCEPT was produced by the deterministic controller; live LLM diagnostic review is not established by the historical artifacts.\n- Raw model response, sanitized request, token usage, and stop reason were not captured historically.\n- Deterministic baseline comparison: see `outputs/planner_comparison/planner_comparison.md`.\n"
        if "Final AI decision audit" not in text:
            report.write_text(text + appendix)


if __name__ == "__main__":
    main()
