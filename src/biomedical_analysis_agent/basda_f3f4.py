"""Offline BASDA F3--F4: adaptive actions, EVSI, and robust sharing.

The module is synthetic by design.  It supplies an auditable research
benchmark without executing an LLM or changing the protected Project 4
workflows.  Latent quantities are configuration-level diagnostic qualities;
they are not biological effects.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np


DIAGNOSTICS = ("performance", "robustness", "stability")
WEIGHTS = np.array([0.4, 0.3, 0.3])
BENCHMARK_EVSI_SAMPLES = 24


def _logsumexp(values: np.ndarray) -> float:
    pivot = float(np.max(values))
    return pivot + math.log(float(np.sum(np.exp(values - pivot))))


def _mvn_logpdf(value: np.ndarray, mean: np.ndarray, covariance: np.ndarray) -> float:
    sign, logdet = np.linalg.slogdet(covariance)
    if sign <= 0:
        raise ValueError("Predictive covariance must be positive definite.")
    delta = value - mean
    return float(-0.5 * (len(value) * math.log(2 * math.pi) + logdet + delta @ np.linalg.solve(covariance, delta)))


@dataclass(frozen=True)
class ObservationOperator:
    """Linear observation operator and action-specific noise covariance."""

    latent_indices: tuple[int, ...]
    noise_covariance: tuple[tuple[float, ...], ...]

    @property
    def H(self) -> np.ndarray:
        width = max(self.latent_indices) + 1
        matrix = np.zeros((len(self.latent_indices), width))
        for row, index in enumerate(self.latent_indices):
            matrix[row, index] = 1.0
        return matrix

    @property
    def R(self) -> np.ndarray:
        return np.asarray(self.noise_covariance, dtype=float)


@dataclass(frozen=True)
class ScientificExperimentAction:
    """F3 typed action contract."""

    action_id: str
    strategy_id: str
    experiment_type: str
    diagnostic_dimensions: tuple[str, ...]
    observation_operator: ObservationOperator
    computational_cost: float
    required_resources: Mapping[str, float]
    compatibility_requirements: tuple[str, ...]
    randomization_protocol: Mapping[str, object]
    evidence_provenance: str
    execute: Callable[[np.ndarray, np.random.Generator], np.ndarray] | None = field(default=None, repr=False, compare=False)

    def validate(self, latent_dimension: int) -> None:
        supported = {"full", "performance_only", "perturbation_robustness", "random_initialization_stability", "unevaluated_configuration"}
        if self.experiment_type not in supported:
            raise ValueError(f"Unsupported experiment type: {self.experiment_type}")
        if not self.action_id or not self.strategy_id or self.computational_cost <= 0:
            raise ValueError("Actions require identifiers and positive cost.")
        if len(self.observation_operator.latent_indices) != len(self.diagnostic_dimensions):
            raise ValueError("Observation dimensions and operator rows disagree.")
        if max(self.observation_operator.latent_indices, default=-1) >= latent_dimension:
            raise ValueError("Observation operator references latent state outside the strategy space.")
        if self.observation_operator.R.shape != (len(self.diagnostic_dimensions),) * 2:
            raise ValueError("Observation covariance has the wrong shape.")
        if np.min(np.linalg.eigvalsh(self.observation_operator.R)) <= 0:
            raise ValueError("Observation covariance must be positive definite.")


def make_action_space(n_configurations: int, *, heterogeneous: bool = True) -> tuple[ScientificExperimentAction, ...]:
    actions: list[ScientificExperimentAction] = []
    noise_by_type = {"full": (0.010, 0.016, 0.014), "unevaluated_configuration": (0.012, 0.018, 0.016), "performance_only": (0.008,), "perturbation_robustness": (0.020,), "random_initialization_stability": (0.018,)}
    for config in range(n_configurations):
        base = config * 3
        costs = {"full": 3.0, "unevaluated_configuration": 3.3, "performance_only": 1.0, "perturbation_robustness": 1.4, "random_initialization_stability": 1.2}
        for kind, dimensions in (("full", DIAGNOSTICS), ("unevaluated_configuration", DIAGNOSTICS), ("performance_only", ("performance",)), ("perturbation_robustness", ("robustness",)), ("random_initialization_stability", ("stability",))):
            variance = np.array(noise_by_type[kind]) * (1.0 + (0.35 if heterogeneous and config % 3 == 1 else 0.0))
            if kind == "full":
                noise = np.diag(variance)
            else:
                noise = np.diag(variance)
            action = ScientificExperimentAction(
                f"{kind}_{config}", f"strategy_{config}", kind, tuple(dimensions),
                ObservationOperator(tuple(base + DIAGNOSTICS.index(d) for d in dimensions), tuple(map(tuple, noise))),
                costs[kind] * (1.25 if heterogeneous and config % 4 == 3 else 1.0),
                {"cpu_seconds": costs[kind]}, ("synthetic_registered_strategy",),
                {"seeded": True, "seed_field": "action_seed"}, "synthetic_latent_observation_model",
            )
            action.validate(3 * n_configurations)
            actions.append(action)
    return tuple(actions)


@dataclass
class GaussianPosterior:
    mean: np.ndarray
    covariance: np.ndarray

    def clone(self) -> "GaussianPosterior":
        return GaussianPosterior(self.mean.copy(), self.covariance.copy())

    def predictive(self, operator: ObservationOperator) -> tuple[np.ndarray, np.ndarray]:
        H, R = operator.H, operator.R
        if H.shape[1] < len(self.mean):
            padded = np.zeros((H.shape[0], len(self.mean)))
            padded[:, :H.shape[1]] = H
            H = padded
        S = H @ self.covariance @ H.T + R
        return H @ self.mean, (S + S.T) / 2

    def update(self, operator: ObservationOperator, observation: Sequence[float]) -> "GaussianPosterior":
        H, R = operator.H, operator.R
        if H.shape[1] < len(self.mean):
            padded = np.zeros((H.shape[0], len(self.mean)))
            padded[:, :H.shape[1]] = H
            H = padded
        z = np.asarray(observation, dtype=float)
        predictive_mean, S = self.predictive(operator)
        cross = self.covariance @ H.T
        gain = np.linalg.solve(S, cross.T).T
        mean = self.mean + gain @ (z - predictive_mean)
        covariance = self.covariance - gain @ cross.T
        covariance = (covariance + covariance.T) / 2
        return GaussianPosterior(mean, covariance)

    def sample(self, rng: np.random.Generator, count: int) -> np.ndarray:
        return rng.multivariate_normal(self.mean, self.covariance, size=count)


def _quality(samples: np.ndarray, n_configurations: int) -> np.ndarray:
    reshaped = samples.reshape(len(samples), n_configurations, 3)
    return np.clip(reshaped, 0.0, 1.0) @ WEIGHTS


def posterior_quality(posterior: GaussianPosterior, n_configurations: int) -> np.ndarray:
    return _quality(posterior.mean[None, :], n_configurations)[0]


def expected_quality(posterior: GaussianPosterior | ModelAveragedPosterior, n_configurations: int) -> np.ndarray:
    """Posterior expected decision quality without collapsing a mixture."""
    if isinstance(posterior, ModelAveragedPosterior):
        return sum(weight * posterior_quality(component, n_configurations) for weight, component in zip(posterior.weights, posterior.components))
    return posterior_quality(posterior, n_configurations)


@dataclass
class ModelAveragedPosterior:
    """Finite covariance-model mixture; never collapsed to one Gaussian."""

    components: list[GaussianPosterior]
    weights: np.ndarray
    gamma_values: tuple[float, ...]

    def clone(self) -> "ModelAveragedPosterior":
        return ModelAveragedPosterior([component.clone() for component in self.components], self.weights.copy(), self.gamma_values)

    def predictive_mixture(self, action: ScientificExperimentAction) -> tuple[np.ndarray, list[np.ndarray]]:
        predictions = [component.predictive(action.observation_operator) for component in self.components]
        return np.asarray([item[0] for item in predictions]), [item[1] for item in predictions]

    def sample_observation(self, action: ScientificExperimentAction, rng: np.random.Generator) -> np.ndarray:
        index = int(rng.choice(len(self.components), p=self.weights))
        means, covariances = self.predictive_mixture(action)
        return rng.multivariate_normal(means[index], covariances[index])

    def update(self, action: ScientificExperimentAction, observation: Sequence[float]) -> "ModelAveragedPosterior":
        means, covariances = self.predictive_mixture(action)
        z = np.asarray(observation)
        log_weights = np.log(self.weights) + np.asarray([_mvn_logpdf(z, means[i], covariances[i]) for i in range(len(self.components))])
        normalizer = _logsumexp(log_weights)
        weights = np.exp(log_weights - normalizer)
        components = [component.update(action.observation_operator, z) for component in self.components]
        return ModelAveragedPosterior(components, weights, self.gamma_values)

    def moments(self) -> GaussianPosterior:
        mean = sum(weight * component.mean for weight, component in zip(self.weights, self.components))
        covariance = sum(weight * (component.covariance + np.outer(component.mean - mean, component.mean - mean)) for weight, component in zip(self.weights, self.components))
        return GaussianPosterior(mean, covariance)

    def sample(self, rng: np.random.Generator, count: int) -> np.ndarray:
        labels = rng.choice(len(self.components), size=count, p=self.weights)
        output = np.empty((count, len(self.components[0].mean)))
        for index, component in enumerate(self.components):
            selected = np.flatnonzero(labels == index)
            if len(selected):
                output[selected] = component.sample(rng, len(selected))
        return output


def kernel(kind: str, n_configurations: int) -> np.ndarray:
    if kind == "independent":
        return np.eye(n_configurations) * 0.04
    if kind == "smooth":
        positions = np.arange(n_configurations)
        return 0.04 * np.exp(-np.abs(positions[:, None] - positions[None, :]) / 2.2)
    if kind == "weak":
        return 0.04 * (0.85 * np.eye(n_configurations) + 0.15 * np.ones((n_configurations, n_configurations)))
    if kind == "antagonistic":
        signs = np.where(np.arange(n_configurations) % 2 == 0, 1.0, -1.0)
        return 0.04 * (0.35 * np.eye(n_configurations) + 0.65 * np.outer(signs, signs))
    raise ValueError(kind)


def latent_covariance(kind: str, n_configurations: int, gamma: float = 1.0) -> np.ndarray:
    config_kernel = (1 - gamma) * kernel("independent", n_configurations) + gamma * kernel(kind, n_configurations)
    return np.kron(config_kernel, np.diag([1.0, 1.0, 1.0]))


def build_posterior(model: str, n_configurations: int, *, truth_kind: str = "smooth") -> GaussianPosterior | ModelAveragedPosterior:
    mean = np.full(3 * n_configurations, 0.5)
    if model == "independent":
        return GaussianPosterior(mean, latent_covariance("independent", n_configurations))
    if model == "structured":
        return GaussianPosterior(mean, latent_covariance("smooth", n_configurations))
    if model == "adaptive_covariance":
        gammas = (0.0, 0.25, 0.5, 0.75, 1.0)
        components = [GaussianPosterior(mean.copy(), latent_covariance(truth_kind if truth_kind != "antagonistic" else "smooth", n_configurations, gamma)) for gamma in gammas]
        return ModelAveragedPosterior(components, np.full(len(gammas), 1 / len(gammas)), gammas)
    raise ValueError(model)


def _as_gaussian(posterior: GaussianPosterior | ModelAveragedPosterior) -> GaussianPosterior:
    return posterior.moments() if isinstance(posterior, ModelAveragedPosterior) else posterior


def expected_simple_regret(posterior: GaussianPosterior | ModelAveragedPosterior, n_configurations: int, *, samples: np.ndarray | None = None, n_samples: int = 3000, seed: int = 1) -> float:
    rng = np.random.default_rng(seed)
    draws = samples if samples is not None else posterior.sample(rng, n_samples)
    qualities = _quality(draws, n_configurations)
    decisions = np.argmax(np.mean(qualities, axis=0))
    return float(np.mean(np.max(qualities, axis=1) - qualities[:, decisions]))


def posterior_probability_within_tolerance(posterior: GaussianPosterior | ModelAveragedPosterior, n_configurations: int, tolerance: float, *, n_samples: int = 1500, seed: int = 1) -> float:
    rng = np.random.default_rng(seed)
    draws = posterior.sample(rng, n_samples)
    qualities = _quality(draws, n_configurations)
    selected = int(np.argmax(np.mean(qualities, axis=0)))
    return float(np.mean(np.max(qualities, axis=1) - qualities[:, selected] <= tolerance))


@dataclass(frozen=True)
class Acquisition:
    action_id: str
    evsi: float
    monte_carlo_se: float
    cost: float
    net_value: float
    per_unit_cost: float
    uncertainty_reduction: float
    feasible: bool
    recommended_strategy: str


def analytical_two_strategy_evsi(mean_difference: float, difference_observation_covariance: float, predictive_variance: float) -> float:
    """Exact EVSI for Delta = d + s Z and a fixed two-strategy decision."""
    if predictive_variance <= 0:
        raise ValueError("Predictive variance must be positive.")
    s = abs(float(difference_observation_covariance)) / math.sqrt(float(predictive_variance))
    d = float(mean_difference)
    if s <= np.finfo(float).eps:
        return 0.0
    ratio = d / s
    phi = math.exp(-0.5 * ratio * ratio) / math.sqrt(2 * math.pi)
    Phi = 0.5 * (1.0 + math.erf(ratio / math.sqrt(2.0)))
    return float(max(0.0, s * phi + d * Phi - max(d, 0.0)))


def estimate_evsi(posterior: GaussianPosterior | ModelAveragedPosterior, action: ScientificExperimentAction, n_configurations: int, *, n_samples: int = 128, seed: int = 1, cost_penalty: float = 0.01) -> Acquisition:
    rng = np.random.default_rng(seed)
    baseline = expected_quality(posterior, n_configurations)
    baseline_value = float(np.max(baseline))
    common_normals = rng.normal(size=(n_samples, len(action.diagnostic_dimensions)))
    if isinstance(posterior, ModelAveragedPosterior):
        component_ids = rng.choice(len(posterior.components), size=n_samples, p=posterior.weights)
        means, covariances = posterior.predictive_mixture(action)
        observations = np.asarray([means[c] + np.linalg.cholesky(covariances[c]) @ common_normals[i] for i, c in enumerate(component_ids)])
    else:
        mean, covariance = posterior.predictive(action.observation_operator)
        observations = mean + common_normals @ np.linalg.cholesky(covariance).T
    values = []
    uncertainties = []
    for observation in observations:
        updated = posterior.update(action.observation_operator if isinstance(posterior, GaussianPosterior) else action, observation) if isinstance(posterior, GaussianPosterior) else posterior.update(action, observation)
        moments = _as_gaussian(updated)
        values.append(float(np.max(expected_quality(updated, n_configurations))))
        uncertainties.append(float(np.trace(moments.covariance)))
    values_array = np.asarray(values)
    evsi_samples = values_array - baseline_value
    evsi = float(np.mean(evsi_samples))
    se = float(np.std(evsi_samples, ddof=1) / np.sqrt(n_samples))
    current = int(np.argmax(baseline))
    return Acquisition(action.action_id, evsi, se, action.computational_cost, evsi - cost_penalty * action.computational_cost, (evsi / action.computational_cost), float(np.trace(_as_gaussian(posterior).covariance) - np.mean(uncertainties)), True, f"strategy_{current}")


def _choose_action(policy: str, posterior: GaussianPosterior | ModelAveragedPosterior, actions: Sequence[ScientificExperimentAction], available: Sequence[ScientificExperimentAction], n_configurations: int, rng: np.random.Generator, step: int, *, evsi_draws: int = BENCHMARK_EVSI_SAMPLES, cost_penalty: float = 0.01, per_unit_cost: bool = False) -> ScientificExperimentAction:
    if policy == "random":
        return available[int(rng.integers(len(available)))]
    if policy == "uniform":
        return sorted(available, key=lambda action: (int(action.strategy_id.split("_")[-1]), action.action_id))[step % len(available)]
    moments = _as_gaussian(posterior)
    if policy == "greedy_quality":
        return max(available, key=lambda action: expected_quality(posterior, n_configurations)[int(action.strategy_id.split("_")[-1])])
    if policy in {"thompson_independent", "thompson_structured"}:
        draw = posterior.sample(rng, 1)[0]
        qualities = _quality(draw[None, :], n_configurations)[0]
        return max(available, key=lambda action: qualities[int(action.strategy_id.split("_")[-1])])
    if policy in {"evsi_independent", "evsi_structured", "evsi_adaptive"}:
        acquisitions = [estimate_evsi(posterior, action, n_configurations, n_samples=evsi_draws, seed=step * 1009 + i, cost_penalty=cost_penalty) for i, action in enumerate(available)]
        return max(zip(available, acquisitions), key=lambda pair: pair[1].per_unit_cost if per_unit_cost else pair[1].net_value)[0]
    raise ValueError(policy)


@dataclass(frozen=True)
class DecisionTrace:
    policy: str
    selected_strategy: int
    regret: float
    budget_used: float
    actions_performed: int
    stopped_reason: str
    action_types: Mapping[str, int]
    evsi_overhead_seconds: float
    posterior_expected_simple_regret: float
    posterior_probability_within_tolerance: float
    near_optimal: bool


def run_policy(policy: str, truth: np.ndarray, actions: Sequence[ScientificExperimentAction], n_configurations: int, budget: float, *, truth_kind: str, seed: int, near_tolerance: float = 0.03, stop_mode: str = "original", cost_penalty: float = 0.01, evsi_draws: int = BENCHMARK_EVSI_SAMPLES, per_unit_cost: bool = False) -> DecisionTrace:
    rng = np.random.default_rng(seed)
    model = "independent" if "independent" in policy or policy in {"random", "uniform", "greedy_quality"} else ("adaptive_covariance" if policy == "evsi_adaptive" else "structured")
    posterior = build_posterior(model, n_configurations, truth_kind=truth_kind)
    available = list(actions)
    used = 0.0
    count = 0
    action_types: dict[str, int] = {}
    overhead = 0.0
    stopped = "budget_exhaustion"
    while available:
        feasible = [action for action in available if used + action.computational_cost <= budget + 1e-12]
        if not feasible:
            stopped = "no_feasible_actions"
            break
        action = _choose_action(policy, posterior, actions, feasible, n_configurations, rng, count, evsi_draws=evsi_draws, cost_penalty=cost_penalty, per_unit_cost=per_unit_cost)
        if policy.startswith("evsi"):
            import time
            start = time.perf_counter()
            acquisition = estimate_evsi(posterior, action, n_configurations, n_samples=evsi_draws, seed=seed + count, cost_penalty=cost_penalty)
            overhead += time.perf_counter() - start
            if stop_mode == "original" and acquisition.net_value <= 0:
                stopped = "insufficient_net_evsi"
                break
        index = int(action.strategy_id.split("_")[-1])
        z = truth[list(action.observation_operator.latent_indices)]
        noise = rng.multivariate_normal(np.zeros(len(z)), action.observation_operator.R)
        observation = z + noise
        if isinstance(posterior, ModelAveragedPosterior):
            posterior = posterior.update(action, observation)
        else:
            posterior = posterior.update(action.observation_operator, observation)
        used += action.computational_cost
        count += 1
        action_types[action.experiment_type] = action_types.get(action.experiment_type, 0) + 1
        available.remove(action)
        interim_regret = expected_simple_regret(posterior, n_configurations, n_samples=400, seed=seed + count + 1000)
        interim_probability = posterior_probability_within_tolerance(posterior, n_configurations, near_tolerance, n_samples=400, seed=seed + count + 2000)
        if stop_mode == "original" and interim_regret <= 0.005:
            stopped = "posterior_expected_simple_regret"
            break
        if stop_mode == "original" and interim_probability >= 0.95:
            stopped = "posterior_probability_within_tolerance"
            break
    means = _as_gaussian(posterior)
    selected = int(np.argmax(expected_quality(posterior, n_configurations)))
    true_quality = _quality(truth[None, :], n_configurations)[0]
    regret = float(np.max(true_quality) - true_quality[selected])
    posterior_regret = expected_simple_regret(posterior, n_configurations, n_samples=1500, seed=seed + 777)
    posterior_probability = posterior_probability_within_tolerance(posterior, n_configurations, near_tolerance, n_samples=1500, seed=seed + 778)
    return DecisionTrace(policy, selected, regret, used, count, stopped, action_types, overhead, posterior_regret, posterior_probability, regret <= near_tolerance)


def run_regret_benchmark(*, n_replicates: int = 100, seed: int = 20261129, budgets: Sequence[float] = (4.0, 8.0), n_configurations: int = 8) -> dict[str, object]:
    policies = ("random", "uniform", "greedy_quality", "thompson_independent", "thompson_structured", "evsi_independent", "evsi_structured", "evsi_adaptive")
    scenarios = {"correct_smooth": "smooth", "weak_similarity": "weak", "antagonistic": "antagonistic"}
    actions = make_action_space(n_configurations)
    traces: list[dict[str, object]] = []
    for scenario, truth_kind in scenarios.items():
        for budget in budgets:
            for replicate in range(n_replicates):
                rng = np.random.default_rng(seed + replicate + int(budget * 1000))
                truth = rng.multivariate_normal(np.full(3 * n_configurations, 0.5), latent_covariance(truth_kind, n_configurations))
                for policy_index, policy in enumerate(policies):
                    trace = run_policy(policy, truth, actions, n_configurations, budget, truth_kind=truth_kind, seed=seed + replicate * 100 + policy_index)
                    item = asdict(trace)
                    item.update({"scenario": scenario, "budget": budget, "replicate": replicate})
                    traces.append(item)
    return {"protocol": {"seed": seed, "n_replicates": n_replicates, "policies": policies, "budgets": list(budgets), "evsi_mc_samples": BENCHMARK_EVSI_SAMPLES, "llm_api_call_made": False, "paired_latent_truths": True}, "traces": traces}


def summarize_benchmark(results: Mapping[str, object]) -> list[dict[str, object]]:
    rows = results["traces"]
    summaries = []
    keys = sorted({(row["scenario"], row["budget"], row["policy"]) for row in rows})
    for scenario, budget, policy in keys:
        selected = [row for row in rows if (row["scenario"], row["budget"], row["policy"]) == (scenario, budget, policy)]
        regrets = np.asarray([row["regret"] for row in selected])
        mean_regret = float(np.mean(regrets))
        margin = 1.96 * float(np.std(regrets, ddof=1)) / np.sqrt(len(regrets))
        summaries.append({"scenario": scenario, "budget": budget, "policy": policy, "mean_regret": mean_regret, "mean_regret_ci95_low": mean_regret - margin, "mean_regret_ci95_high": mean_regret + margin, "median_regret": float(np.median(regrets)), "regret_sd": float(np.std(regrets, ddof=1)), "near_optimal_rate": float(np.mean([row["near_optimal"] for row in selected])), "mean_budget_used": float(np.mean([row["budget_used"] for row in selected])), "mean_actions": float(np.mean([row["actions_performed"] for row in selected])), "mean_evsi_overhead_seconds": float(np.mean([row["evsi_overhead_seconds"] for row in selected])), "mean_posterior_expected_simple_regret": float(np.mean([row["posterior_expected_simple_regret"] for row in selected]))})
    return summaries


def write_benchmark_artifacts(output_dir: str | Path, results: Mapping[str, object]) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    payload = dict(results)
    payload["summary"] = summarize_benchmark(results)
    baseline = {(row["scenario"], row["budget"], row["replicate"]): row["regret"] for row in results["traces"] if row["policy"] == "random"}
    paired = []
    for policy in results["protocol"]["policies"]:
        if policy == "random":
            continue
        for scenario in sorted({row["scenario"] for row in results["traces"]}):
            for budget in results["protocol"]["budgets"]:
                differences = [row["regret"] - baseline[(scenario, budget, row["replicate"])] for row in results["traces"] if row["policy"] == policy and row["scenario"] == scenario and row["budget"] == budget]
                values = np.asarray(differences)
                mean = float(np.mean(values)); margin = 1.96 * float(np.std(values, ddof=1)) / np.sqrt(len(values))
                paired.append({"policy": policy, "baseline": "random", "scenario": scenario, "budget": budget, "mean_regret_difference": mean, "ci95_low": mean - margin, "ci95_high": mean + margin})
    payload["paired_comparisons_vs_random"] = paired
    (output / "f3f4_results.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    (output / "experiment_manifest.json").write_text(json.dumps(results["protocol"], indent=2, sort_keys=True) + "\n")
    try:
        import matplotlib.pyplot as plt
        summary = payload["summary"]
        for scenario in sorted({row["scenario"] for row in summary}):
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            for policy in results["protocol"]["policies"]:
                rows = [r for r in summary if r["scenario"] == scenario and r["policy"] == policy]
                axes[0].plot([r["budget"] for r in rows], [r["mean_regret"] for r in rows], marker="o", label=policy)
                axes[1].plot([r["budget"] for r in rows], [r["mean_evsi_overhead_seconds"] for r in rows], marker="o", label=policy)
            axes[0].set(title=f"{scenario}: regret vs budget", xlabel="Budget", ylabel="Mean final simple regret")
            axes[1].set(title=f"{scenario}: acquisition overhead", xlabel="Budget", ylabel="Seconds")
            axes[0].legend(fontsize=7, ncol=2)
            fig.tight_layout(); fig.savefig(output / f"{scenario}_regret_overhead.png", dpi=180); plt.close(fig)
        # Cross-policy allocation and posterior-risk summaries for the full
        # benchmark.  Raw traces retain the per-action provenance.
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for policy in results["protocol"]["policies"]:
            rows = [r for r in summary if r["scenario"] == "correct_smooth" and r["budget"] == 8.0 and r["policy"] == policy]
            if rows:
                axes[0].bar(policy, rows[0]["mean_posterior_expected_simple_regret"], color="#4C78A8")
                axes[1].bar(policy, rows[0]["mean_evsi_overhead_seconds"], color="#F58518")
        axes[0].set_title("Posterior expected simple regret (smooth, budget 8)"); axes[0].tick_params(axis="x", rotation=70)
        axes[1].set_title("Acquisition overhead (smooth, budget 8)"); axes[1].tick_params(axis="x", rotation=70)
        fig.tight_layout(); fig.savefig(output / "posterior_regret_and_overhead.png", dpi=180); plt.close(fig)
    except ImportError:
        pass
    report = ["# BASDA F3–F4 synthetic benchmark", "", "All policies received identical latent truths and budgets within each replicate. Truth was hidden from policy selection. Mean regret intervals are Monte Carlo 95% intervals across the 100 paired replicates.", "", "| Scenario | Budget | Policy | Mean regret (95% CI) | Near-optimal | Budget used | Actions | EVSI overhead (s) |", "|---|---:|---|---:|---:|---:|---:|---:|"]
    for row in payload["summary"]:
        report.append(f"| {row['scenario']} | {row['budget']:.1f} | {row['policy']} | {row['mean_regret']:.4f} [{row['mean_regret_ci95_low']:.4f}, {row['mean_regret_ci95_high']:.4f}] | {row['near_optimal_rate']:.3f} | {row['mean_budget_used']:.2f} | {row['mean_actions']:.2f} | {row['mean_evsi_overhead_seconds']:.4f} |")
    report += ["", "## Interpretation", "", "EVSI is estimated by common-random-number Monte Carlo from the action-specific predictive distribution. The acquisition rule is EVSI minus 0.01 times action cost; EVSI per unit cost is recorded by the estimator but is not the primary rule.", "", "The covariance-model mixture updates component posteriors and model probabilities by predictive marginal likelihood. It cannot recover antagonistic relationships because its candidate family contains only independent-to-smooth-positive kernels.", "", "These synthetic results do not establish biological validity or posterior calibration. The real Multiome pilot was not run in this milestone.", ""]
    (output / "f3f4_summary.md").write_text("\n".join(report))
