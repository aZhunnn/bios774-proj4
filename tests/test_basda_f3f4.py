import numpy as np

from biomedical_analysis_agent.basda_f3f4 import (
    analytical_two_strategy_evsi,
    GaussianPosterior,
    ModelAveragedPosterior,
    ObservationOperator,
    build_posterior,
    estimate_evsi,
    expected_simple_regret,
    latent_covariance,
    make_action_space,
)


def test_scalar_and_vector_gaussian_updates_match_batch_recomputation():
    mean = np.zeros(2)
    covariance = np.array([[1.0, 0.3], [0.3, 2.0]])
    operator = ObservationOperator((0, 1), ((0.2, 0.05), (0.05, 0.4)))
    posterior = GaussianPosterior(mean, covariance).update(operator, [1.0, -0.5])
    H = operator.H
    R = operator.R
    S = H @ covariance @ H.T + R
    expected_mean = mean + covariance @ H.T @ np.linalg.solve(S, np.asarray([1.0, -0.5]) - H @ mean)
    expected_covariance = covariance - covariance @ H.T @ np.linalg.solve(S, H @ covariance)
    assert np.allclose(posterior.mean, expected_mean)
    assert np.allclose(posterior.covariance, expected_covariance)


def test_action_contract_and_predictive_distribution():
    actions = make_action_space(3)
    assert {a.experiment_type for a in actions} == {"full", "unevaluated_configuration", "performance_only", "perturbation_robustness", "random_initialization_stability"}
    posterior = build_posterior("structured", 3)
    action = next(a for a in actions if a.experiment_type == "full")
    mean, covariance = posterior.predictive(action.observation_operator)
    assert mean.shape == (3,)
    assert covariance.shape == (3, 3)


def test_zero_information_action_has_zero_evsi():
    posterior = GaussianPosterior(np.full(3, 0.5), np.eye(3) * 0.04)
    action = __import__("biomedical_analysis_agent.basda_f3f4", fromlist=["ScientificExperimentAction"]).ScientificExperimentAction(
        "zero", "strategy_0", "performance_only", ("performance",), ObservationOperator((0,), ((1e9,),)), 1.0, {}, (), {}, "test"
    )
    estimate = estimate_evsi(posterior, action, 1, n_samples=200, seed=3)
    assert abs(estimate.evsi) < 1e-4


def test_evsi_is_nonnegative_in_analytic_limit_and_model_weights_update():
    posterior = build_posterior("adaptive_covariance", 3, truth_kind="smooth")
    action = next(a for a in make_action_space(3) if a.experiment_type == "full")
    estimate = estimate_evsi(posterior, action, 3, n_samples=400, seed=5)
    assert estimate.monte_carlo_se >= 0
    observation = np.array([0.9, 0.2, 0.8])
    updated = posterior.update(action, observation)
    second_action = next(a for a in make_action_space(3) if a.experiment_type == "full" and a.strategy_id == "strategy_1")
    updated = updated.update(second_action, np.array([0.2, 0.8, 0.1]))
    assert isinstance(updated, ModelAveragedPosterior)
    assert np.isclose(np.sum(updated.weights), 1.0)
    assert not np.allclose(updated.weights, posterior.weights)


def test_expected_simple_regret_is_zero_for_known_best_strategy():
    mean = np.array([0.9, 0.1, 0.1, 0.2, 0.2, 0.2])
    posterior = GaussianPosterior(mean, np.eye(6) * 1e-12)
    assert expected_simple_regret(posterior, 2, n_samples=200, seed=1) == 0.0


def test_two_strategy_analytical_evsi_handles_equal_separation_and_zero_information():
    equal = analytical_two_strategy_evsi(0.0, 1.0, 1.0)
    assert np.isclose(equal, 1 / np.sqrt(2 * np.pi))
    assert analytical_two_strategy_evsi(0.5, 0.0, 1.0) == 0.0
    assert analytical_two_strategy_evsi(-0.5, 1.0, 1.0) >= 0.0
