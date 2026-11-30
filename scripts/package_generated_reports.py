"""Offline final-submission packaging for the two saved live analysis runs.

This script deliberately reads only saved artifacts and figures. It does not
profile data, execute a plan, contact a provider, or recompute metrics.
"""

from __future__ import annotations

import argparse
import shutil
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image

from biomedical_analysis_agent.reporting import regenerate_saved_report


FIGURE_NAME = "figure_2_unified_scientific_diagnostics.pdf"
PNG_NAME = "S11_scientific_diagnostics.png"
ROCO_PNG_NAME = "S8_scientific_diagnostics.png"


def _copy_tree_contents(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        target = destination / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)


def _markdown_pages(markdown_path: Path, pdf_path: Path, figure_path: Path, title: str) -> None:
    """Export readable Markdown text and the actual saved diagnostic image."""
    lines = markdown_path.read_text().splitlines()
    with PdfPages(pdf_path) as pdf:
        page_lines: list[str] = []

        def flush() -> None:
            if not page_lines:
                return
            fig = plt.figure(figsize=(8.5, 11), facecolor="white")
            ax = fig.add_axes([0.09, 0.06, 0.82, 0.88])
            ax.axis("off")
            y = 0.99
            for line in page_lines:
                if line.startswith("# "):
                    size, weight, gap = 16, "bold", 0.045
                elif line.startswith("## "):
                    size, weight, gap = 11.5, "bold", 0.032
                elif line.startswith("### "):
                    size, weight, gap = 10, "bold", 0.026
                else:
                    size, weight, gap = 8.6, "normal", 0.019
                clean = line.lstrip("# ") if line.startswith("#") else line
                chunks = textwrap.wrap(clean, width=112) or [""]
                for chunk in chunks:
                    ax.text(0, y, chunk, fontsize=size, fontweight=weight, va="top", family="DejaVu Sans")
                    y -= gap
            fig.suptitle(title, fontsize=8, x=0.09, ha="left", y=0.975, color="#555555")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
            page_lines.clear()

        # Keep pages comfortably readable rather than shrinking the whole report.
        for line in lines:
            page_lines.append(line)
            if len(page_lines) >= 43:
                flush()
        flush()

        image = Image.open(figure_path).convert("RGB")
        fig = plt.figure(figsize=(8.5, 11), facecolor="white")
        ax = fig.add_axes([0.05, 0.12, 0.90, 0.78])
        ax.imshow(image)
        ax.axis("off")
        fig.text(0.05, 0.06, "Saved scientific diagnostic visualization; embedded during offline export.", fontsize=9)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)


def package(root: Path, output: Path) -> dict[str, str]:
    multiome = root / "outputs" / "live_multiome"
    roco = root / "outputs" / "live_roco"
    if not (multiome / "evaluation_metrics.json").exists() or not (roco / "evaluation_metrics.json").exists():
        raise FileNotFoundError("Expected saved live execution artifacts were not found.")

    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    multiome_figures = figures / "multiome"
    roco_figures = figures / "rocov2"
    _copy_tree_contents(multiome / "figures", multiome_figures)
    _copy_tree_contents(roco / "figures", roco_figures)

    report1 = output / "generated_report_1.md"
    report2 = output / "generated_report_2.md"
    regenerate_saved_report(multiome, report1, figure_link=f"figures/multiome/{FIGURE_NAME}")
    regenerate_saved_report(roco, report2, figure_link=f"figures/rocov2/{FIGURE_NAME}")
    _markdown_pages(report1, output / "generated_report_1.pdf", multiome_figures / PNG_NAME, "Generated Report 1 - Multiome")
    _markdown_pages(report2, output / "generated_report_2.pdf", roco_figures / ROCO_PNG_NAME, "Generated Report 2 - ROCOv2")

    shutil.copy2(root / "basda_report" / "report.pdf", output / "report.pdf")
    readme = output / "README.md"
    readme.write_text(
        "# BIOS 774 Project 4 submission package\n\n"
        "- `generated_report_1.*`: live Anthropic-planned Multiome analysis.\n"
        "- `generated_report_2.*`: live Anthropic-planned ROCOv2 analysis.\n"
        "- `report.pdf`: final BASDA academic report; BASDA experiments are Multiome-only.\n"
        "\n## Provenance\n\n"
        "The historical runs used Anthropic `claude-haiku-5-5` for planning with no deterministic planning fallback. Their post-execution ACCEPT decisions came from the deterministic feedback controller. The generated reports in this directory were regenerated offline from saved artifacts; no scientific evaluation or provider request is made by the regeneration command.\n\n"
        "## Offline regeneration\n\n"
        "```bash\nPYTHONPATH=src python scripts/package_generated_reports.py\n```\n\n"
        "The live execution reproducibility template is `./scripts/run_real_evaluation.sh llm`; it requires credentials and makes provider requests. The exact historical command that created the preserved `outputs/live_*` directories is not reconstructed.\n"
    )
    return {"output": str(output), "report1": str(report1), "report2": str(report2)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Package saved live reports without running analysis or making API calls.")
    parser.add_argument("--output", type=Path, default=Path("submission"))
    args = parser.parse_args()
    print(package(Path(__file__).resolve().parents[1], args.output.resolve()))


if __name__ == "__main__":
    main()
