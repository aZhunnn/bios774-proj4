from pathlib import Path

from biomedical_analysis_agent.visualization import create_multiome_figure, create_roco_figure, create_unified_scientific_figure


def test_multiome_scientific_figure_uses_saved_metrics(tmp_path: Path):
    result = create_multiome_figure(tmp_path, figure_id="S11", metrics={"cluster_sizes": {"0": 2, "1": 3}, "paired_cosine_mean": 0.16, "shuffled_cosine_mean": 0.15, "paired_neighbor_accuracy": 0.5, "n_pairs": 2})
    assert result["status"] == "created"
    assert "cluster_sizes" in result["panels"]
    assert Path(result["path"]).exists()


def test_roco_scientific_figure_uses_quality_and_retrieval_metrics(tmp_path: Path):
    result = create_roco_figure(tmp_path, figure_id="S8", metrics={"matched_mean_similarity": 0.11, "shuffled_mean_similarity": 0.12, "retrieval_recall_at_k": 0.04, "matched_pairs": 136, "valid_image_fraction": 1.0, "empty_text_fraction": 0.0, "duplicate_fraction": 0.0})
    assert result["status"] == "created"
    assert "recall_at_5_vs_random" in result["panels"]
    assert Path(result["path"]).exists()


def test_unified_figure_contains_six_saved_metric_panels(tmp_path: Path):
    result = create_unified_scientific_figure(
        tmp_path / "figure_2.pdf",
        multiome_metrics={
            "cluster_sizes": {"0": 2, "1": 3},
            "paired_cosine_mean": 0.16,
            "shuffled_cosine_mean": 0.15,
            "paired_neighbor_accuracy": 0.5,
            "n_pairs": 2,
        },
        roco_metrics={
            "valid_image_fraction": 1.0,
            "empty_text_fraction": 0.0,
            "duplicate_fraction": 0.0,
            "matched_mean_similarity": 0.11,
            "shuffled_mean_similarity": 0.12,
            "retrieval_recall_at_k": 0.04,
            "matched_pairs": 136,
        },
    )
    assert result["status"] == "created"
    assert len(result["panels"]) == 6
    assert result["format"] == "pdf"
    assert Path(result["path"]).exists()
