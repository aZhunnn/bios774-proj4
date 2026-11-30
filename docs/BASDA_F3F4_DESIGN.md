# BASDA F3–F4 implementation and audit

## F1–F2 audit

The existing F1 strategy space is a constrained Cartesian enumeration of three
modality/representation pairs, three embedding sizes, and three cluster counts,
with `components >= 2 * clusters`; it currently yields 24 registered
configurations. F2 uses diagonal variance 0.04 and either a smooth positive,
block, or antagonistic covariance kernel. The scalar update is the exact
rank-one normal update. Observation noise is independent scalar variance 0.01
in the benchmark. The favorable latent vectors are drawn from the same fitted
positive kernel used by the structured posterior; the unfavorable run uses a
valid antagonistic two-family covariance and a misspecified positive model.
The paired RMSE comparison shares latent truths, observation noise, and order;
held-out configurations are not observed, although their prior/posterior means
remain part of the predictive state. The reported intervals are paired
Monte-Carlo intervals, not population confidence intervals.

## F3 action design

`basda_f3f4.py` adds typed `ScientificExperimentAction` records for full,
performance-only, perturbation-robustness, random-initialization-stability,
and previously unevaluated-configuration actions. Each action records its
linear observation operator, positive-definite noise covariance, cost,
resources, compatibility, randomization protocol, and provenance. The
synthetic callbacks are explicit latent observation models; they do not claim
to be real Multiome execution.

For posterior \(N(\mu,V)\), action \(a\) uses \(Z=H_a f+\epsilon\),
\(\epsilon\sim N(0,R_a)\). The implementation uses

\[
S=H_aVH_a^T+R_a,\quad
\mu'=\mu+VH_a^TS^{-1}(z-H_a\mu),\quad
V'=V-VH_a^TS^{-1}H_aV,
\]

with linear solves rather than explicit matrix inverses. Scalar and vector
observations, correlated within-action errors, and hypothetical updates are
tested against the batch formulas.

## F4 EVSI and stopping

EVSI is estimated from action-specific posterior-predictive observations using
common random numbers. The primary action score is `EVSI - 0.01 * cost`; EVSI
per cost is also recorded as a sensitivity quantity. The controller separately
tracks cost, posterior uncertainty reduction, Monte-Carlo standard error,
recommended strategy, acquisition overhead, expected simple regret, and the
posterior probability of being within the near-optimality tolerance. It stops
on budget exhaustion, no feasible action, nonpositive net EVSI, expected
simple-regret threshold, or posterior probability threshold.

## Robust covariance averaging

The adaptive model is a five-component mixture with gamma values
`0, .25, .5, .75, 1`; each component interpolates independent and smooth
positive covariance. Component weights update by stable predictive marginal
likelihoods, and posterior means/covariances use total covariance. Posterior
sampling samples a component first. The mixture cannot recover antagonistic
relationships because its candidate family contains no negative-correlation
kernel; this limitation is intentional and reported in the benchmark.

## Benchmark and real-data boundary

The completed benchmark uses 100 paired replicates, three latent covariance
scenarios, budgets 4 and 8, eight policies, and four configurations. The large
eight-configuration run was computationally stopped; the four-configuration
run is the reproducible principal result. EVSI uses 24 Monte-Carlo draws in
the sweep, while unit tests use 200–400 draws. This precision/runtime tradeoff
is recorded in `experiment_manifest.json`.

F4.2 adds a bounded real-data pilot in `basda_real.py`. It binds each action
type to registered Multiome `AnalysisPlan` callbacks, uses the original sparse
HDF5 source, records cache/provenance metadata, and reserves a final subset.
The pilot is exploratory and does not establish biological truth.

The available registered building blocks are `rna_normalize` + `pca_reduce` for
RNA, `atac_tfidf_lsi` for ATAC, `paired_projection_alignment` for paired
diagnostics, `clustering` + `cluster_diagnostics` for performance/stability,
and the existing sparse-safe Multiome adapter. Action callbacks should cache
these representation artifacts by strategy and seed. Performance-only actions
can reuse the embedding and clustering artifacts; perturbation actions need
seeded subset executions; initialization-stability actions need repeated
clustering seeds. Actual runtime savings must be measured because profiling,
normalization, and artifact loading may dominate a partial diagnostic. A final
assessment must be a separate held-out protocol and cannot feed acquisition.
