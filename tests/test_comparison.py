import json

from biomedical_analysis_agent.comparison import load_historical_agent_record, plan_from_record, write_policy_comparison_unavailable


def test_historical_baseline_records_are_read_only_and_recover_subset():
    record = load_historical_agent_record("original_deterministic", "outputs/final_multiome")
    assert record.manifest["seed"] == 2026
    assert len(record.barcodes) == 256
    assert record.plan["ordered_steps"]
    assert record.metrics["n_pairs"] == 256


def test_recorded_plan_with_legacy_boolean_assumptions_rehydrates():
    record = load_historical_agent_record("original_deterministic", "outputs/final_multiome")
    plan = plan_from_record(record.plan)
    assert plan.assumptions == ()
    assert plan.planning_supported is True
    assert plan.ordered_steps[0].tool_id == "profile_dataset"


def test_policy_comparison_unavailable_is_explicit(tmp_path):
    result = write_policy_comparison_unavailable(tmp_path, "missing live candidate set")
    assert result["status"] == "not_run"
    assert result["independent_executions"] is False
    assert json.loads((tmp_path / "policy_comparison.json").read_text())["reason"] == "missing live candidate set"
