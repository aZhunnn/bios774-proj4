# Experimental Bayesian scientific strategy selection

This extension is available only through `--bayesian-experimental`. It wraps
validated, registered `AnalysisPlan` objects; it does not execute arbitrary
candidate code and does not change the default Project 4 workflow.

For candidate (m), the working state is

\[
\theta_m=(\theta_{m,P},\theta_{m,R},\theta_{m,S}),\qquad
\theta_{m,j}\sim N(\mu_{0,j},\tau_{0,j}^2)
\]

and normalized diagnostic evidence uses

\[
z_{m,j,t}\mid\theta_{m,j}\sim N(\theta_{m,j},\sigma_j^2).
\]

The conjugate update is

\[
V_{new}=\left(V_{old}^{-1}+\sigma^{-2}\right)^{-1},\qquad
\mu_{new}=V_{new}\left(\mu_{old}/V_{old}+z/\sigma^2\right).
\]

The defaults are (μ_0=0.5), (τ_0=0.25), and (σ=0.20). These are
working decision-model posteriors, not calibrated posterior distributions for
biological effects. Repeated evaluations can overlap in observations, so the
implementation does not claim cell-level or diagnostic-component independence.

Utility is

\[
U(m,\theta)=0.4\theta_P+0.3\theta_R+0.3\theta_S
-0.10\,cost_m/B.
\]

Weights, prior parameters, penalty, and budget are configurable. Sampled
normalized values are clipped to `[0, 1]` for utility calculation while the
untransformed posterior mean and variance remain in the trace. Relative costs
are configured resource units, not measured wall-clock time; actual runtime is
recorded separately.

The common protocol evaluates silhouette in a fixed paired RNA/ATAC reference,
normalizing it as `(silhouette + 1) / 2`; perturbation robustness and
random-initialization stability use adjusted Rand index normalized as
`(ARI + 1) / 2`. Degenerate clusters, nonfinite values, preprocessing failures,
and insufficient observations fail evaluation rather than receive a favorable
score. The reference representation is an analytical preference, not biological
ground truth, and exploratory clusters are not validated cell types.

The deterministic fixture supplies RNA-only PCA/K-means, ATAC-only LSI/K-means,
joint RNA/ATAC PCA/K-means, and an alternative joint configuration. Initial
exploration evaluates unseen eligible candidates; subsequent allocation uses
multi-objective Thompson sampling. Final selection is restricted to successfully
evaluated eligible candidates and uses posterior expected utility, never a prior
alone.

In the recorded synthetic demonstration, the ATAC-only candidate failed the
explicit small-cluster degeneracy rule. This is evidence about that candidate's
configuration on that fixture, not evidence that ATAC analysis is scientifically
unsuitable. Failed rounds record no diagnostic observations and therefore do not
update the posterior or receive a favorable score.

## Protected Project 4 comparison

The comparison workflow reads `outputs/final_multiome` and
`outputs/live_multiome` as immutable historical records. It recovered the first
256 paired barcodes, seed `2026`, the recorded H5 path, and each recorded plan
without inferring missing configured costs. It then reran both plans on that
same subset using the Bayesian common protocol. Historical representation-
specific metrics remain separate and are not directly compared with the common
protocol results.

Policy ablation requires an accepted live-LLM candidate set. If live planning is
unavailable, `policy_comparison.json` is explicitly marked `not_run`; the
deterministic fixture is never relabeled as an LLM candidate set.

The Anthropic boundary uses the previously recorded `claude-haiku-5-5` model,
an 8192-token configurable output limit, and prompt-constrained JSON rather than
an unverified provider-specific schema. Thinking and other non-text blocks are
excluded from JSON extraction. Response metadata and categorized parsing errors
are retained in planning attempts; token exhaustion receives a compact-response
retry instruction, while malformed JSON and invalid candidate plans receive
different targeted feedback.

Live LLM proposals and expensive real Multiome experiments are intentionally out
of scope for this milestone. A future integration must pass structured LLM
proposals through the same local plan validator and registered execution path.
