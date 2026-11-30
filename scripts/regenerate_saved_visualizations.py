"""Regenerate scientific figures and report sections from saved run artifacts.

This script does not call an LLM or rerun the analytical plans. It uses the
metrics persisted by the historical live runs; future executions use the same
artifact-aware dispatch through ``visualization_summary``.
"""

from __future__ import annotations

import json
from pathlib import Path

from biomedical_analysis_agent.visualization import create_unified_scientific_figure


ROOT = Path(__file__).resolve().parents[1]


def update_report(path: Path, dataset_type: str, figure_path: str) -> None:
    text = path.read_text()
    marker = "\n## Figures\n"
    methods = "\n## Selected computational methods\n\n"
    if dataset_type == "multiome":
        methods += "- RNA preprocessing: library-size scaling to 10,000 counts per cell, log1p transformation, and top-feature selection with the accepted plan's `max_features=2000`.\n- ATAC preprocessing: sparse TF-IDF followed by truncated SVD/LSI with 16 components.\n- Clustering representation: the live plan used RNA-only PCA with 16 components and six exploratory K-means clusters; the deterministic baseline used joint RNA/ATAC PCA and three clusters.\n- Concordance representation: RNA and ATAC were constructed separately, then each was truncated to the shared width of 16 columns and row-normalized before cosine similarity. No learned cross-modal alignment was used, so the coordinate systems are not semantically aligned.\n"
    else:
        methods += "- Image quality: image decoding/verification and dimension summaries; no pretrained image encoder was used.\n- Caption quality: whitespace-tokenized word lengths, empty-caption fraction, and duplicate-caption fraction.\n- Association: grayscale 16x16 image pixels (256 columns) and TF-IDF caption features (maximum 512 terms) were truncated to their common width before cosine similarity; no shared learned representation or alignment was used. Matched versus seeded shuffled similarity and Recall@5 used the full candidate pool.\n"
    start_methods = text.find("\n## Selected computational methods\n")
    if start_methods >= 0:
        end_methods = text.find(marker, start_methods)
        text = text[:start_methods] + methods + text[end_methods:]
    else:
        text = text.replace(marker, methods + marker, 1)
    start = text.find("\n## Figures\n")
    end = text.find("\n## Diagnostics and limitations", start)
    if start >= 0 and end >= 0:
        section = f"\n## Figures\n\n- [Unified scientific diagnostic figure]({figure_path})\n- Generated from the saved `evaluation_metrics.json` files; no placeholder artifact-availability plot is used.\n"
        if dataset_type == "multiome":
            section += "- The figure uses persisted cluster sizes and concordance metrics; embedding coordinates were not persisted and are not invented.\n"
        else:
            section += "- The figure uses persisted quality and association metrics; individual caption lengths were not persisted and are not invented.\n"
        text = text[:start] + section + text[end:]
    limitations = "\n## Diagnostics and limitations\n"
    validation_note = "- Plan validation establishes structural validity, executability, and constraint compliance; it does not establish biological or statistical validity. `ACCEPT` means technically complete and sufficiently valid to report with limitations, not scientifically conclusive.\n"
    if validation_note not in text:
        text = text.replace(limitations, limitations + "\n" + validation_note, 1)
    path.write_text(text)


def process() -> None:
    multiome = ROOT / "outputs" / "live_multiome"
    roco = ROOT / "outputs" / "live_roco"
    multiome_metrics = json.loads((multiome / "evaluation_metrics.json").read_text())
    roco_metrics = json.loads((roco / "evaluation_metrics.json").read_text())
    figure_name = "figure_2_unified_scientific_diagnostics.pdf"
    multiome_figure = create_unified_scientific_figure(multiome / "figures" / figure_name, multiome_metrics=multiome_metrics, roco_metrics=roco_metrics)
    roco_figure = create_unified_scientific_figure(roco / "figures" / figure_name, multiome_metrics=multiome_metrics, roco_metrics=roco_metrics)
    for output, dataset_type, report_name, figure in [
        (multiome, "multiome", "generated_report_1.md", multiome_figure),
        (roco, "roco", "generated_report_2.md", roco_figure),
    ]:
        (output / "visualization_manifest.json").write_text(json.dumps({
            "dataset_type": dataset_type,
            "source_metrics": ["evaluation_metrics.json"],
            "figure": figure,
            "llm_planning_rerun": False,
        }, indent=2, sort_keys=True) + "\n")
        update_report(output / report_name, dataset_type, f"figures/{figure_name}")


def main() -> None:
    process()


if __name__ == "__main__":
    main()
