import numpy as np

from biomedical_analysis_agent.basda import (
    GaussianInformationSharing,
    StrategySpace,
    covariance_matrix,
    run_controlled_experiment,
    SharingScenario,
)


def test_strategy_space_is_registered_and_unique():
    space = StrategySpace()
    configs = space.enumerate()
    space.validate_unique()
    assert len(configs) > 0
    assert len({c.configuration_id for c in configs}) == len(configs)
    assert all(c.n_components >= 2 * c.n_clusters for c in configs)


def test_correlated_gaussian_update_shares_information():
    prior = np.full(3, 0.5)
    covariance = covariance_matrix("favorable_positive", 3)
    posterior = GaussianInformationSharing(prior, covariance, 0.01)
    posterior.observe(0, 0.9)
    assert posterior.mean[1] > 0.5
    assert posterior.covariance[1, 1] < covariance[1, 1]
    assert posterior.n_observations == 1


def test_controlled_experiment_is_reproducible_and_has_both_methods():
    scenario = SharingScenario("test", "favorable_positive", "favorable_positive", "test")
    first = run_controlled_experiment(scenario=scenario, n_replicates=12, seed=19)
    second = run_controlled_experiment(scenario=scenario, n_replicates=12, seed=19)
    assert first["final_structured"] == second["final_structured"]
    assert first["final_independent"] == second["final_independent"]
    assert first["final_structured"]["rmse_mean"] < first["final_independent"]["rmse_mean"]
