# BIOS 774 Project 4

`biomedical_analysis_agent` is an objective-driven biomedical analysis package. It profiles multimodal data, detects evidence-based challenges, proposes registry-constrained plans, validates dependencies and budgets, executes safe tools, computes diagnostics, and writes provenance-rich reports.

## Reproducible real-data runs

From the repository root, install the local package and run either deterministic or live planning. The package requires Python 3.10 or newer; runtime dependencies used by the adapters and analysis tools include NumPy, SciPy, scikit-learn, h5py, Pillow, and pytest for testing. Install the project environment with:

```bash
python -m pip install -e .
```

The following wrapper runs both real datasets with the same bounded settings used for the final evaluations:

```bash
./scripts/run_real_evaluation.sh deterministic
```

For live Anthropic planning, configure the key without putting it in shell history:

```bash
read -s "ANTHROPIC_API_KEY?Anthropic API key: "
export ANTHROPIC_API_KEY
./scripts/run_real_evaluation.sh llm
```

Outputs are written to `outputs/deterministic_multiome` and `outputs/deterministic_roco` for this wrapper, or `outputs/llm_multiome` and `outputs/llm_roco` for live runs. Existing historical directories should be preserved; set `OUTPUT_ROOT` to a new verification directory when rerunning. Dataset paths are configurable with `MULTIOME_DATASET` and `ROCO_DATASET`.

Live mode checks `ANTHROPIC_API_KEY` before starting and exits with an error if it is absent. It does not silently fall back to deterministic planning. The historical live results in `outputs/live_multiome` and `outputs/live_roco` are preserved and should not be rerun when credentials are unavailable.

Example with configurable paths:

```bash
OUTPUT_ROOT=outputs/verification \
MULTIOME_DATASET=/path/to/multiome.h5 \
ROCO_DATASET=/path/to/roco_subset \
./scripts/run_real_evaluation.sh deterministic
```

## Tests

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src pytest -q
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m compileall -q src tests
git diff --check
```

The F4.2 real-data pilot is reproducible without an Anthropic call:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -c 'from biomedical_analysis_agent.basda_real import run_real_pilot; run_real_pilot()'
```

It writes only to `outputs/basda_real_pilot` and reads the original Multiome
HDF5 file without copying or modifying it.

The F5 offline feedback verification is:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -c 'from biomedical_analysis_agent.basda_f5 import run_offline_f5_fixture; run_offline_f5_fixture()'
```

Live feedback is not run automatically. After explicit authorization and
configuration of `ANTHROPIC_API_KEY`, the live boundary must be invoked with
`FeedbackTransport(mode="live", allow_live=True)`; it has no silent fallback.

The bounded F5.1 real-data replay experiment is:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m biomedical_analysis_agent.basda_f5_1_cli \
  --feedback-mode replay --adaptive-cells 320 --calibration-cells 64 \
  --final-cells 128 --acquisition-draws 512 --scientific-budget 5 \
  --max-feedback-calls 2 --output-dir outputs/basda_f5_1
```

This command makes zero API calls.

The package does not execute arbitrary LLM-generated code. Plans are accepted only after local registry, dependency, parameter, objective-coverage, and resource validation.
