import numpy as np
import pytest

from biomedical_analysis_agent.basda_real import DATASET, RealPilot, _candidate_plan, _subset
from biomedical_analysis_agent.bayesian_extension import make_multiome_candidates
from biomedical_analysis_agent.contracts import ResourceConstraints, ScientificObjective
from biomedical_analysis_agent.challenges import assess_challenges
from biomedical_analysis_agent.execution import load_execution_data
from biomedical_analysis_agent.profiling import profile_path


@pytest.mark.skipif(not __import__("pathlib").Path(DATASET).exists(), reason="real Multiome source is not mounted")
def test_real_modality_callbacks_execute_registered_plans(tmp_path):
    resources = ResourceConstraints(max_samples_inspected=32, max_features_inspected=100, max_runtime_seconds=300, max_memory_gb=8, max_candidates=4)
    profile = profile_path(DATASET, "multiome", resources=resources)
    objective = ScientificObjective("Explore cellular subpopulations and clustering.", "exploratory_clustering", ("cluster_assignments",), executable=True)
    assessment = assess_challenges(profile, objective, resources=resources)
    data = load_execution_data(DATASET, "multiome", max_samples=32, max_rna_features=80, max_atac_features=80)
    order = np.arange(32)
    pilot = RealPilot(tmp_path, data, profile, [], {"adaptive": order, "perturbation": order[:24], "final": order[24:], "calibration": order[:8]}, resources)
    bases = make_multiome_candidates(profile, objective, assessment, resources=resources)
    candidates = [_candidate_plan(bases[i], f"test_{i}", name, 8, 3, 80) for i, name in enumerate(("rna", "atac", "joint"))]
    pilot.candidates = candidates
    for candidate in candidates:
        result = pilot.evaluate(candidate, "full")
        assert result["success"], result
        assert set(result["evidence"]) == {"performance", "robustness", "stability"}
    actions = pilot.actions()
    assert {action.experiment_type for action in actions} == {"full", "unevaluated_configuration", "performance_only", "perturbation_robustness", "random_initialization_stability"}
    assert all(action.execute is not None for action in actions)
