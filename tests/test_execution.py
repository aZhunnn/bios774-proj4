from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from biomedical_analysis_agent.challenges import assess_challenges
from biomedical_analysis_agent.contracts import AnalysisStep, ResourceConstraints
from biomedical_analysis_agent.execution import execute_plan, load_execution_data
from biomedical_analysis_agent.objective import interpret_objective
from biomedical_analysis_agent.planning import plan_analysis
from biomedical_analysis_agent.profiling import profile_dataset
from biomedical_analysis_agent.reporting import write_execution_outputs
from biomedical_analysis_agent.validation import validate_plan

from test_foundation import image_text_fixture, multiome_fixture


def _plan(payload, objective_text, dataset_type):
    profile = profile_dataset(payload, dataset_type=dataset_type)
    objective = interpret_objective(objective_text, profile)
    assessment = assess_challenges(profile, objective)
    plan, validation = plan_analysis(profile, objective, assessment)
    assert validation.planning_valid
    return profile, objective, assessment, plan


def test_multiome_execution_order_metrics_and_reproducibility(tmp_path: Path):
    payload = multiome_fixture()
    payload["modalities"]["rna"]["matrix"] = [[3, 0, 1, 0, 2, 0], [0, 2, 0, 1, 0, 3], [4, 0, 2, 0, 1, 0], [0, 1, 0, 2, 0, 1]]
    payload["modalities"]["atac"]["matrix"] = [[1, 0, 0, 1, 0, 0], [0, 1, 1, 0, 0, 1], [1, 0, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1]]
    profile, objective, assessment, plan = _plan(payload, "Identify cell populations", "multiome")
    first = execute_plan(plan, profile, {"kind": "manifest", "modalities": payload["modalities"], "source": "synthetic-fixture"}, tmp_path / "one", seed=2026)
    second = execute_plan(plan, profile, {"kind": "manifest", "modalities": payload["modalities"], "source": "synthetic-fixture"}, tmp_path / "two", seed=2026)
    assert [item["step_id"] for item in first["trace"]] == [step.step_id for step in plan.ordered_steps]
    assert all(item["status"] == "executed" for item in first["trace"])
    assert first["metrics"] == second["metrics"]
    assert first["metrics"]["silhouette"] is not None


def test_failed_upstream_step_skips_dependents(tmp_path: Path):
    payload = multiome_fixture()
    profile, objective, assessment, plan = _plan(payload, "Identify cell populations", "multiome")
    data = {"kind": "manifest", "modalities": {"rna": {"matrix": [[1, 0], [0, 1]]}, "atac": {}}, "source": "broken-fixture"}
    result = execute_plan(plan, profile, data, tmp_path / "failed")
    statuses = {item["step_id"]: item["status"] for item in result["trace"]}
    assert statuses["s04_atac"] == "failed"
    assert statuses["s05_reduce"] == "skipped"
    assert statuses["s06_cluster"] == "skipped"


def test_real_image_records_execute_and_report_matches_metrics(tmp_path: Path):
    image_dir = tmp_path / "images"; image_dir.mkdir()
    records = []
    for index, color in enumerate(((255, 0, 0), (0, 255, 0))):
        path = image_dir / f"img-{index}.png"
        Image.new("RGB", (16 + index, 16), color).save(path)
        records.append({"sample_id": f"img-{index}", "image_path": str(path), "caption": f"radiology finding {index}", "split": "test"})
    payload = {"modalities": {"images": {"type": "image", "sample_ids": [x["sample_id"] for x in records], "sample_count": 2}, "reports": {"type": "text", "sample_ids": [x["sample_id"] for x in records], "sample_count": 2, "records": records}}}
    profile, objective, assessment, plan = _plan(payload, "Assess image-text association", "roco")
    result = execute_plan(plan, profile, {"kind": "roco", "records": records, "source": "synthetic-image-fixture"}, tmp_path / "roco", seed=2026)
    assert result["metrics"]["matched_pairs"] == 2
    validation = validate_plan(plan, profile, assessment, mode="execution")
    paths = write_execution_outputs(tmp_path / "roco", profile=profile, assessment=assessment, plan=plan, validation=validation, execution=result)
    saved = json.loads(Path(paths["evaluation_metrics"]).read_text())
    assert saved["matched_pairs"] == result["metrics"]["matched_pairs"]
    assert Path(paths["report"]).exists()
    assert list((tmp_path / "roco" / "figures").glob("*.png"))


def test_validator_rejects_leakage_and_execution_rejects_unavailable_tool():
    profile, objective, assessment, plan = _plan(multiome_fixture(), "Identify cell populations", "multiome")
    leaked = replace(plan.ordered_steps[0], fit_scope="test")
    leakage_result = validate_plan(replace(plan, ordered_steps=(leaked,) + plan.ordered_steps[1:]), profile, assessment)
    assert "leakage_risk" in {issue.code for issue in leakage_result.issues}
    unavailable = replace(plan.ordered_steps[0], tool_id="svd_reduce")
    execution_result = validate_plan(replace(plan, ordered_steps=(unavailable,) + plan.ordered_steps[1:]), profile, assessment, mode="execution")
    assert execution_result.executable_now is False
    assert "tool_unavailable" in {issue.code for issue in execution_result.issues}

