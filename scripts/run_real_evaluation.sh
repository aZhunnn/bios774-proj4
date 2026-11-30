#!/bin/sh
set -eu

mode="${1:-deterministic}"
case "$mode" in
  deterministic|llm) ;;
  *) echo "usage: $0 deterministic|llm" >&2; exit 2 ;;
esac

output_root="${OUTPUT_ROOT:-outputs}"
multiome_dataset="${MULTIOME_DATASET:-/Users/wenqingzhu/Documents/bios774project3/data/real/multiome/pbmc_granulocyte_sorted_10k_filtered_feature_bc_matrix.h5}"
roco_dataset="${ROCO_DATASET:-/Users/wenqingzhu/Documents/bios774project3/data/real/roco_v2/subset}"

planner_args="--planner deterministic"
if [ "$mode" = "llm" ]; then
  if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
    echo "error: llm mode requires ANTHROPIC_API_KEY; no deterministic fallback is enabled" >&2
    exit 3
  fi
  planner_args="--planner llm --llm-provider anthropic --llm-model claude-haiku-5-5"
fi

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m biomedical_analysis_agent.cli \
  --dataset-type multiome \
  --dataset-path "$multiome_dataset" \
  --objective "Identify cellular subpopulations and assess RNA-ATAC concordance." \
  $planner_args --execute --enable-feedback --max-revisions 2 \
  --max-cells 256 --max-rna-features 300 --max-atac-features 500 \
  --memory-gb 12 --max-runtime-seconds 600 \
  --output-dir "${output_root}/${mode}_multiome" --report-name generated_report_1 --seed 2026

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m biomedical_analysis_agent.cli \
  --dataset-type roco \
  --dataset-path "$roco_dataset" \
  --objective "Assess image-report data quality and characterize cross-modal relationships." \
  $planner_args --execute --enable-feedback --max-revisions 2 \
  --max-samples 150 --memory-gb 8 --max-runtime-seconds 600 \
  --output-dir "${output_root}/${mode}_roco" --report-name generated_report_2 --seed 2026
