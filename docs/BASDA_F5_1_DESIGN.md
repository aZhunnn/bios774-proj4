# BASDA F5.1 real scientific-agent integration

`basda_f5_1.py` implements a bounded real Multiome experiment with disjoint
calibration, adaptive, and procedural final subsets. Each policy receives an
isolated posterior, action history, executor cache, and budget. The common
initial exploration consists of `rna_8_3`, `atac_8_3`, and `joint_8_3`, charged
to every policy.

Calibration measures registered-plan wall time and records cold versus cache-hit
execution. Configured costs are runtime ratios to the median cold full
calibration execution. The observation covariance remains a simple fixed pilot
covariance and is not presented as a biological likelihood.

Replay and deterministic feedback can introduce `atac_32_3`. Its plan is
constructed from the existing registered ATAC LSI path, validated locally, and
given an expanded structured posterior/action. In the primary replay run, the
proposal was directly executed as a callback check but was not selected by
acquisition and its observation was not incorporated into the posterior.

Final diagnostics are run only after adaptive decisions on the reserved final
subset. They include performance, perturbation robustness, initialization
stability, and `Q = 0.4P + 0.3R + 0.3S`. They are procedural held-out
diagnostics, not independent biological validation.

The live mode is intentionally rejected by the CLI during this implementation
stage. No Anthropic API call is made; replay is the end-to-end integration
verification mode.
