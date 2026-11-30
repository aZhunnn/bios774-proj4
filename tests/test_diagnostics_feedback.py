from __future__ import annotations

from pathlib import Path

import numpy as np

from biomedical_analysis_agent.challenges import assess_challenges
from biomedical_analysis_agent.contracts import FeedbackAction
from biomedical_analysis_agent.controller import run_feedback_controller
from biomedical_analysis_agent.diagnostics import benjamini_hochberg, clustering_diagnostics, finite_permutation_test, two_group_comparison
from biomedical_analysis_agent.objective import interpret_objective
from biomedical_analysis_agent.planning import plan_analysis
from biomedical_analysis_agent.profiling import profile_dataset

from test_foundation import multiome_fixture


def test_metric_denominators_and_finite_p_value():
    result = finite_permutation_test(0.9, [0.1, 0.2, 0.9, 0.3])
    assert result["n_permutations"] == 4
    assert result["extreme_count"] == 1
    assert result["p_value"] == 0.4


def test_small_cluster_and_stability_diagnostic():
    embedding = np.asarray([[0.0], [0.1], [5.0], [5.1], [10.0]])
    labels = np.asarray([0, 0, 1, 1, 2])
    diagnostic = clustering_diagnostics(embedding, labels, n_clusters=3)
    assert diagnostic.metrics["min_cluster_size"] == 1
    assert diagnostic.status == "warning"
    assert len(diagnostic.metrics["stability_scores"]) == 3


def test_two_group_comparison_and_invalid_groups():
    valid = two_group_comparison([1, 2, 3, 8, 9, 10], ["A", "A", "A", "B", "B", "B"], n_permutations=99)
    assert valid["status"] == "ok"
    assert valid["n_group_1"] == 3 and valid["n_group_2"] == 3
    assert valid["effect_size_cohens_d"] is not None
    invalid = two_group_comparison([1, 2, 3], ["A", "A", "A"], n_permutations=9)
    assert invalid["status"] == "unsupported"
    adjusted = benjamini_hochberg([0.001, 0.02, 0.8])
    assert adjusted[0] <= adjusted[1] <= 1.0


def test_feedback_controller_revises_once_and_preserves_attempts(tmp_path: Path):
    payload = multiome_fixture()
    payload["modalities"]["rna"]["matrix"] = [[3, 0, 1, 0, 2, 0], [0, 2, 0, 1, 0, 3], [4, 0, 2, 0, 1, 0], [0, 1, 0, 2, 0, 1]]
    payload["modalities"]["atac"]["matrix"] = [[1, 0, 0, 1, 0, 0], [0, 1, 1, 0, 0, 1], [1, 0, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1]]
    profile = profile_dataset(payload, dataset_type="multiome")
    objective = interpret_objective("Identify cell populations", profile)
    assessment = assess_challenges(profile, objective)
    plan, validation = plan_analysis(profile, objective, assessment)
    assert validation.planning_valid
    result = run_feedback_controller(plan, profile, assessment, {"kind": "manifest", "modalities": payload["modalities"], "source": "fixture"}, tmp_path, seed=2026, max_revisions=2)
    assert result["status"] == "completed"
    assert len(result["attempts"]) >= 1
    assert result["decisions"][-1]["action"] in {"ACCEPT", "STOP"}
    assert len({attempt["plan_id"] for attempt in result["attempts"]}) == len(result["attempts"])
