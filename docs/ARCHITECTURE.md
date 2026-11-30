# BIOS 774 Project 4 Architecture

Status: design specification only. This document describes a new package,
`biomedical_analysis_agent`, and does not modify Project 3.

## Purpose

Project 4 is an independently executable scientific-analysis agent. It accepts
a dataset description or local dataset, a scientific objective, and explicit
resource limits. It profiles the evidence available in the data, detects
analytical challenges, selects a feasible analysis strategy from a typed tool
catalog, executes only validated steps, evaluates quantitative evidence, and
produces reproducible artifacts and a report.

The central architectural rule is:

```text
objective + data evidence -> bounded plan proposal -> deterministic validation
                           -> executable dependency graph -> diagnostics
                           -> bounded feedback/replanning -> evidence-grounded report
```

The LLM may interpret objectives, rank registered alternatives, and explain
rationale. It may not invent tools, change metrics, bypass dependencies, read
test data for selection, or claim unsupported biomedical conclusions.

## Project 3 inspection and reuse boundary

Project 3 was inspected at `/Users/wenqingzhu/Documents/bios774project3`.
Its implemented package is `src/multimodal_agent/`; its architecture notes also
document the earlier Project 1/2 control-plane lineage. The following utilities
are proven reuse candidates:

| Project 3 utility | Project 4 use | Reuse approach |
|---|---|---|
| `contracts.py` (`DatasetBundle`, `DatasetProfile`, `PairingReport`, typed validation records) | Input/profile/provenance concepts | Reuse the concepts and field semantics; define Project 4 contracts with the broader analysis-step schema. |
| `inspection.py` (`inspect_dataset`) | Modality dimensions, missingness, sparsity, labels, pairing | Adapt behind a Project 4 `Profiler` protocol; preserve sparse-safe and ID-aware behavior. |
| `validation.py` (`validate_plan`) | Registry membership, modality compatibility, pairing, memory/sample checks | Generalize from representation plans to ordered tool-step graphs. |
| `registry.py` | Capability-constrained candidate catalog | Retain the allow-list pattern and extend entries with inputs, outputs, parameters, dependencies, metrics, and resource bounds. |
| `roco.py` / `roco_workflow.py` | ROCOv2 image-caption records and split handling | Wrap as a Project 4 image/text adapter; do not hard-code retrieval as the only objective. |
| `multiome.py` / `multiome_workflow.py` | Sparse 10x RNA/ATAC loading, barcode alignment, feature filtering, LSI preprocessing | Wrap as a Project 4 paired-omics adapter; preserve no-densification behavior. |
| `llm_planner.py` | Structured Anthropic request/response handling, JSON extraction, retry diagnostics, local validation | Port behind a provider-neutral planner interface; Anthropic remains opt-in and is not needed for offline tests. |
| `feedback.py` | Bounded metric-driven revise/stop pattern | Generalize thresholds to objective-specific evaluation criteria and remaining budgets. |
| `reporting.py` | JSON plus Markdown reporting and rationale capture | Extend to the Project 4 output contract and stable report names. |
| `cli.py` | Single-command configuration, resource flags, planning-only mode | Rebuild as an independent `biomedical-analysis` entry point. |

Project 4 must not import files by filesystem path or rely on a sibling checkout.
The preferred boundary is a small optional installed compatibility package or
well-defined adapters that depend on public package imports. If Project 3 is
not installed, Project 4 must still run its metadata, toy-fixture, and baseline
workflow. Do not edit Project 3 to make this work.

## Package architecture

```text
biomedical_analysis_agent/
  __init__.py
  cli.py                 # executable entry point
  config.py              # run configuration and resource budgets
  contracts.py           # typed public schemas
  profiling.py           # deterministic profile and challenge detection
  objective.py           # objective taxonomy and interpretation
  planning.py            # deterministic planner plus optional LLM planner
  llm.py                 # provider boundary; Anthropic is opt-in
  registry.py            # registered tools and capability queries
  validation.py          # plan, dependency, parameter, and budget checks
  execution.py           # topological execution and failure capture
  diagnostics.py         # metrics, stability, and diagnostic policies
  feedback.py            # bounded revise/stop decisions
  artifacts.py           # content-addressed-ish run manifest and file tracking
  reporting.py            # figures, methods summary, Markdown and JSON outputs
  adapters/
    base.py              # adapter protocols
    roco_v2.py           # image/text adapter
    multiome.py          # paired RNA/ATAC adapter
    generic.py           # CSV/NPZ/metadata fixtures
  tools/
    shared.py            # profiling, split, QC, reduction, evaluation tools
    image_text.py        # image/text-specific tools
    rna_atac.py          # RNA/ATAC-specific tools
  tests/
    fixtures/
    test_objective_adaptation.py
    test_validation.py
    test_execution.py
    test_reporting.py
docs/
```

The dependency direction is one-way: adapters and tools implement protocols;
the registry describes them; planning selects them; validation gates them;
execution runs them; reporting consumes recorded results. Tools must not call
the LLM or silently select another tool.

## Runtime flow

1. Load config, objective, seed, data references, and hard resource limits.
2. Load only enough data for deterministic profiling and adapter validation.
3. Interpret the objective into a normalized objective class while preserving
   the original text.
4. Detect challenges from measurable evidence: incomplete pairing, duplicates,
   sparsity, missingness, low sample size, class imbalance, image/text quality,
   feature dimensionality, label availability, and resource constraints.
5. Query the registry for feasible tools and assemble a structured plan, using
   deterministic rules when no LLM is configured.
6. Validate schema, tool capabilities, parameter bounds, dependencies, data
   leakage rules, and the resource budget before execution.
7. Execute the dependency graph in topological order. Every step records inputs,
   outputs, parameters, seed, status, runtime, warnings, and artifact paths.
8. Compute objective-specific diagnostics on validation data; reserve test data
   for final reporting.
9. Stop, or request at most the configured number of distinct registry-valid
   revisions using the recorded evidence.
10. Generate the output contract, methods summary, figures, and report.

## Design tradeoffs

- A small registry is less expressive than free-form code generation, but makes
  scientific validity, testing, and resource control inspectable.
- Typed plans add implementation work, but prevent malformed or impossible LLM
  outputs from reaching numerical code.
- Deterministic baselines are less ambitious than foundation models, but make
  adaptation tests and offline reproducibility possible.
- Modality adapters preserve domain-specific correctness while the analysis
  planner stays objective-driven rather than dataset-driven.
- Bounded replanning may stop before finding the best method, intentionally
  trading theoretical optimality for auditable behavior and finite runtime.

