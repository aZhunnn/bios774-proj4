from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from biomedical_analysis_agent.challenges import assess_challenges
from biomedical_analysis_agent.objective import interpret_objective
from biomedical_analysis_agent.profiling import profile_dataset


def multiome_fixture(*, paired: bool = True, labels: bool | None = False, batch: bool | None = None) -> dict:
    rna_ids = ["cell-1", "cell-2", "cell-3", "cell-4"]
    atac_ids = rna_ids if paired else ["cell-1", "cell-2", "cell-5", "cell-6"]
    return {
        "modalities": {
            "rna": {"type": "scrna", "format": "fixture", "sample_ids": rna_ids, "sample_count": 4, "feature_count": 120, "sparse": True, "missing_count": 1, "labels_available": labels, "batch_metadata_available": batch},
            "atac": {"type": "scatac", "format": "fixture", "sample_ids": atac_ids, "sample_count": 4, "feature_count": 5000, "sparse": True, "labels_available": labels, "batch_metadata_available": batch},
        }
    }


def image_text_fixture() -> dict:
    ids = ["img-1", "img-2", "img-3"]
    return {"modalities": {"images": {"type": "image", "format": "fixture", "sample_ids": ids, "sample_count": 3, "feature_count": 4096, "batch_metadata_available": False}, "reports": {"type": "text", "format": "fixture", "sample_ids": ids, "sample_count": 3, "records": [{"sample_id": item, "caption": "radiology finding"} for item in ids], "batch_metadata_available": False}}}


def test_profile_preserves_unknown_metadata_and_detects_pairing_challenges():
    profile = profile_dataset(multiome_fixture(paired=False, labels=None, batch=None), dataset_type="multiome")
    objective = interpret_objective("assess RNA-ATAC concordance", profile)
    assessment = assess_challenges(profile, objective)
    assert profile.pairing.status == "partial"
    assert profile.labels_available is None
    assert profile.batch_metadata_available is None
    statuses = {item.code: item.status.value for item in assessment.challenges}
    assert statuses["incomplete_modality_pairing"] == "detected_from_observed_evidence"
    assert statuses["label_metadata_unknown"] == "suspected_but_unverified"
    assert statuses["batch_effects_possible"] == "suspected_but_unverified"


def test_objectives_differ_on_same_dataset():
    profile = profile_dataset(multiome_fixture(), dataset_type="multiome")
    cluster = interpret_objective("identify cell populations", profile)
    association = interpret_objective("assess RNA-ATAC concordance", profile)
    comparison = interpret_objective("compare cell groups", profile)
    assert cluster.normalized == "exploratory_clustering"
    assert association.normalized == "cross_modal_association"
    assert comparison.normalized == "group_comparison"
    assert association.pairing_requirement == "required"
    assert comparison.executable is False


def test_image_text_profile_is_exactly_paired():
    profile = profile_dataset(image_text_fixture(), dataset_type="roco")
    assert profile.pairing.status == "exact"
    assert profile.modalities[0].modality_type == "image"
    assert profile.modalities[1].modality_type == "text"


def test_cli_smoke_for_both_modality_combinations(tmp_path: Path):
    for name, dataset_type, payload, objective in (
        ("multiome", "multiome", multiome_fixture(), "Identify cell populations and assess RNA-ATAC concordance"),
        ("roco", "roco", image_text_fixture(), "Assess image-text association"),
    ):
        manifest = tmp_path / f"{name}.json"
        manifest.write_text(json.dumps(payload))
        output = tmp_path / f"{name}_output"
        result = subprocess.run([sys.executable, "-m", "biomedical_analysis_agent.cli", "--dataset-type", dataset_type, "--dataset-path", str(manifest), "--objective", objective, "--output-dir", str(output), "--inspect-only"], check=True, capture_output=True, text=True)
        assert '"status": "inspected"' in result.stdout
        for filename in ("dataset_profile.json", "scientific_objective.json", "challenge_assessment.json", "run_manifest.json"):
            document = json.loads((output / filename).read_text())
            assert document
        assert json.loads((output / "dataset_profile.json").read_text())["pairing"]["status"] in {"exact", "partial"}

