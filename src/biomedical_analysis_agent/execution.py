"""Safe bounded DAG execution and lightweight CPU biomedical tools."""

from __future__ import annotations

import hashlib
import io
import json
import random
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .contracts import AnalysisPlan, AnalysisStep, DatasetProfile, ResourceConstraints, ToolStatus, jsonable
from .registry import get_tool
from .validation import validate_plan


@dataclass
class Artifact:
    artifact_id: str
    artifact_type: str
    value: Any
    producer_step: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionContext:
    dataset: dict[str, Any]
    profile: DatasetProfile
    output_dir: Path
    seed: int
    resources: ResourceConstraints
    artifacts: dict[str, Artifact] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    figures: list[dict[str, Any]] = field(default_factory=list)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_execution_data(dataset_path: str | Path, dataset_type: str, *, max_samples: int = 1024, max_rna_features: int = 2000, max_atac_features: int = 5000) -> dict[str, Any]:
    """Load bounded numerical/record data for execution, without network access."""
    path = Path(dataset_path)
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text())
        return {
            "kind": "manifest",
            "modalities": payload.get("modalities", payload),
            "labels": payload.get("labels"),
            "groups": payload.get("groups"),
            "outcome": payload.get("outcome"),
            "source": str(path),
            "source_fingerprint": _hash_file(path),
        }
    if dataset_type == "multiome":
        return _load_multiome(path, max_samples=max_samples, max_rna_features=max_rna_features, max_atac_features=max_atac_features)
    if dataset_type == "roco":
        return _load_roco(path, max_samples=max_samples)
    raise ValueError("Execution requires a JSON manifest or a supported multiome/roco path.")


def _load_multiome(path: Path, *, max_samples: int, max_rna_features: int, max_atac_features: int) -> dict[str, Any]:
    try:
        import h5py
        from scipy import sparse
    except ImportError as exc:
        raise RuntimeError("Real Multiome execution requires h5py and scipy.") from exc
    if not path.exists():
        raise FileNotFoundError(path)
    with h5py.File(path, "r") as handle:
        group = handle["matrix"] if "matrix" in handle else handle
        data = np.asarray(group["data"])
        indices = np.asarray(group["indices"])
        indptr = np.asarray(group["indptr"])
        shape = tuple(int(x) for x in np.asarray(group["shape"]))
        matrix = sparse.csc_matrix((data, indices, indptr), shape=shape).tocsr()
        barcodes = tuple((x.decode() if isinstance(x, bytes) else str(x)) for x in group["barcodes"][...])
        feature_group = group.get("features")
        names = np.asarray(feature_group["id"] if feature_group is not None and "id" in feature_group else np.arange(matrix.shape[0]))
        feature_types = np.asarray(feature_group["feature_type"] if feature_group is not None and "feature_type" in feature_group else [])
        decoded_types = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in feature_types]) if feature_types.size else np.asarray([])
        rna_mask = decoded_types == "Gene Expression" if decoded_types.size else np.zeros(matrix.shape[0], dtype=bool)
        atac_mask = decoded_types == "Peaks" if decoded_types.size else np.zeros(matrix.shape[0], dtype=bool)
        if not rna_mask.any() or not atac_mask.any():
            raise ValueError("10x HDF5 file does not expose both Gene Expression and Peaks feature types.")
        cells = np.arange(min(max_samples, matrix.shape[1]))
        rna = matrix[rna_mask][:, cells].T.tocsr()
        atac = matrix[atac_mask][:, cells].T.tocsr()
        rna = _top_sparse_features(rna, max_rna_features)
        atac = _top_sparse_features(atac, max_atac_features)
        ids = tuple(barcodes[index] for index in cells)
    return {"kind": "multiome", "rna": rna, "atac": atac, "sample_ids": ids, "source": str(path), "source_fingerprint": _hash_file(path)}


def _top_sparse_features(matrix, limit: int):
    if matrix.shape[1] <= limit:
        return matrix
    variance = np.asarray(matrix.multiply(matrix).mean(axis=0) - np.square(matrix.mean(axis=0))).ravel()
    keep = np.argsort(variance)[-limit:]
    return matrix[:, keep].tocsr()


def _load_roco(path: Path, *, max_samples: int) -> dict[str, Any]:
    import csv
    records = []
    for split in ("train", "valid", "test"):
        csv_path = path / f"{split}_captions.csv"
        if not csv_path.exists():
            continue
        with csv_path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or []
            image_field = next((x for x in fields if x.lower() in {"image", "image_name", "filename", "file", "id"}), fields[0] if fields else "image")
            text_field = next((x for x in fields if x.lower() in {"caption", "text", "report", "description"}), fields[1] if len(fields) > 1 else "caption")
            for row in reader:
                image_name = str(row.get(image_field, "")).strip()
                caption = str(row.get(text_field, "")).strip()
                if image_name and caption:
                    source = next((candidate for candidate in (path / f"{split}_images" / image_name, path / "images" / split / image_name) if candidate.exists()), None)
                    zip_source = next((candidate for candidate in (path / f"{split}_images.zip", path / "images" / f"{split}_images.zip", path / "{split}_images.zip") if candidate.exists()), None)
                    record = {"sample_id": Path(image_name).stem, "image_path": str(source) if source else None, "caption": caption, "split": split}
                    if zip_source is not None and source is None:
                        record["image_zip"] = str(zip_source)
                        record["image_member"] = image_name
                    records.append(record)
                if len(records) >= max_samples:
                    break
    if not records:
        raise ValueError(f"No valid ROCOv2 records found under {path}.")
    return {"kind": "roco", "records": records, "sample_ids": tuple(item["sample_id"] for item in records), "source": str(path), "source_fingerprint": str(path)}


def _open_record_image(record: Mapping[str, Any]):
    from PIL import Image
    path = record.get("image_path")
    if path:
        return Image.open(path)
    zip_path, member = record.get("image_zip"), record.get("image_member")
    if zip_path and member:
        with zipfile.ZipFile(zip_path) as archive:
            data = archive.read(member)
        return Image.open(io.BytesIO(data))
    raise FileNotFoundError("ROCO record has no image path or ZIP member.")


def _value(context: ExecutionContext, name: str):
    if name in context.artifacts:
        return context.artifacts[name].value
    return context.dataset.get(name)


def _record_artifact(context: ExecutionContext, step: AnalysisStep, artifact_id: str, value: Any, artifact_type: str, metadata: dict[str, Any] | None = None) -> None:
    context.artifacts[artifact_id] = Artifact(artifact_id, artifact_type, value, step.step_id, metadata or {})


def _profile_tool(context: ExecutionContext, step: AnalysisStep) -> dict[str, Any]:
    return {"profile": context.profile.to_dict(), "source": context.dataset.get("source")}


def _missingness_tool(context: ExecutionContext, step: AnalysisStep) -> dict[str, Any]:
    result = {}
    for modality in context.profile.modalities:
        result[modality.name] = {"missing_count": modality.missing_count, "missing_fraction": modality.missing_fraction}
    return result


def _validate_pairs_tool(context: ExecutionContext, step: AnalysisStep) -> dict[str, Any]:
    return context.profile.pairing.__dict__.copy()


def _rna_tool(context: ExecutionContext, step: AnalysisStep) -> dict[str, Any]:
    matrix = _value(context, "rna")
    if matrix is None:
        matrix = _matrix_from_manifest(context.dataset, "rna")
    from scipy import sparse
    matrix = sparse.csr_matrix(matrix, dtype=float)
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    scale = np.divide(1e4, totals, out=np.zeros_like(totals), where=totals > 0)
    normalized = matrix.multiply(scale[:, None]).tocsr()
    normalized.data = np.log1p(normalized.data)
    limit = int(step.parameters.get("max_features", min(matrix.shape[1], 2000)))
    normalized = _top_sparse_features(normalized, min(limit, normalized.shape[1]))
    return {"embedding_input": normalized, "library_size": totals, "n_samples": normalized.shape[0], "n_features": normalized.shape[1]}


def _atac_tool(context: ExecutionContext, step: AnalysisStep) -> dict[str, Any]:
    matrix = _value(context, "atac")
    if matrix is None:
        matrix = _matrix_from_manifest(context.dataset, "atac")
    from scipy import sparse
    from sklearn.decomposition import TruncatedSVD
    matrix = sparse.csr_matrix(matrix, dtype=float)
    row_totals = np.asarray(matrix.sum(axis=1)).ravel()
    tf = matrix.multiply(1.0 / np.maximum(row_totals, 1.0)[:, None])
    idf = np.log1p(matrix.shape[0] / (1 + np.asarray((matrix > 0).sum(axis=0)).ravel()))
    tfidf = tf.multiply(idf).tocsr()
    n_components = min(int(step.parameters.get("n_components", 16)), max(1, min(tfidf.shape) - 1))
    embedding = TruncatedSVD(n_components=n_components, random_state=context.seed).fit_transform(tfidf)
    return {"embedding": embedding, "tfidf": tfidf, "n_components": n_components}


def _matrix_from_manifest(dataset: Mapping[str, Any], name: str):
    spec = dataset.get("modalities", {}).get(name, {})
    matrix = spec.get("matrix") if isinstance(spec, Mapping) else None
    if matrix is None:
        raise ValueError(f"Execution fixture must provide a '{name}' matrix or a real dataset path.")
    return np.asarray(matrix, dtype=float)


def _pca_tool(context: ExecutionContext, step: AnalysisStep) -> dict[str, Any]:
    from sklearn.decomposition import PCA
    arrays = []
    for name in step.inputs:
        value = _value(context, name)
        if isinstance(value, Mapping) and "embedding_input" in value:
            value = value["embedding_input"].toarray()
        elif isinstance(value, Mapping) and "embedding" in value:
            value = value["embedding"]
        arrays.append(np.asarray(value))
    matrix = np.concatenate(arrays, axis=1)
    n_components = min(int(step.parameters.get("n_components", 16)), max(1, min(matrix.shape)))
    model = PCA(n_components=n_components, random_state=context.seed)
    return {"embedding": model.fit_transform(matrix), "explained_variance": model.explained_variance_ratio_.tolist()}


def _cluster_tool(context: ExecutionContext, step: AnalysisStep) -> dict[str, Any]:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    raw = _value(context, step.inputs[0])
    embedding = np.asarray(raw.get("embedding", raw) if isinstance(raw, Mapping) else raw)
    n_clusters = min(int(step.parameters.get("n_clusters", 3)), max(2, embedding.shape[0] - 1))
    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=context.seed)
    labels = model.fit_predict(embedding)
    silhouette = float(silhouette_score(embedding, labels)) if len(set(labels)) > 1 and len(labels) > n_clusters else float("nan")
    return {"labels": labels, "centers": model.cluster_centers_, "silhouette": silhouette, "cluster_sizes": {str(int(x)): int((labels == x).sum()) for x in sorted(set(labels))}}


def _cluster_diag_tool(context: ExecutionContext, step: AnalysisStep) -> dict[str, Any]:
    value = _value(context, step.inputs[0])
    return {"silhouette": value.get("silhouette"), "cluster_sizes": value.get("cluster_sizes"), "seed": context.seed}


def _paired_alignment_tool(context: ExecutionContext, step: AnalysisStep) -> dict[str, Any]:
    from sklearn.metrics import pairwise_distances
    left = _value(context, "rna_embedding")
    right = _value(context, "atac_embedding")
    if isinstance(left, Mapping):
        left = left.get("embedding", left.get("embedding_input"))
    if hasattr(left, "toarray"):
        left = left.toarray()
    if isinstance(right, Mapping):
        right = right.get("embedding", right.get("embedding_input"))
    if hasattr(right, "toarray"):
        right = right.toarray()
    left = np.asarray(left); right = np.asarray(right)
    n = min(left.shape[1], right.shape[1])
    left = left[:, :n]; right = right[:, :n]
    left = left / np.maximum(np.linalg.norm(left, axis=1, keepdims=True), 1e-12)
    right = right / np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-12)
    similarity = left @ right.T
    matches = np.argmax(similarity, axis=1)
    accuracy = float(np.mean(matches == np.arange(len(matches))))
    observed = float(np.mean(np.diag(similarity)))
    rng = np.random.default_rng(context.seed)
    shuffled = rng.permutation(len(right))
    shuffled_score = float(np.mean(np.sum(left * right[shuffled], axis=1)))
    return {"paired_cosine_mean": observed, "shuffled_cosine_mean": shuffled_score, "paired_neighbor_accuracy": accuracy, "n_pairs": int(len(left))}


def _cross_diag_tool(context: ExecutionContext, step: AnalysisStep) -> dict[str, Any]:
    value = _value(context, step.inputs[0])
    return {"association": dict(value), "seed": context.seed, "interpretation": "Descriptive association only; no clinical inference."}


def _group_comparison_tool(context: ExecutionContext, step: AnalysisStep) -> dict[str, Any]:
    from .diagnostics import two_group_comparison
    outcome = context.dataset.get("outcome")
    groups = context.dataset.get("groups")
    if outcome is None or groups is None:
        spec = context.dataset.get("modalities", {}).get("outcome", {})
        outcome = spec.get("values") if isinstance(spec, Mapping) else None
        groups = context.dataset.get("labels")
    if outcome is None or groups is None:
        return {"status": "unsupported", "reason": "Explicit numeric outcome and group labels are required."}
    return two_group_comparison(outcome, groups, test=str(step.parameters.get("test", "permutation")), seed=context.seed)


def _image_quality_tool(context: ExecutionContext, step: AnalysisStep) -> dict[str, Any]:
    from PIL import Image
    records = context.dataset.get("records", [])
    widths, heights, valid = [], [], 0
    for record in records[: context.resources.max_samples_inspected]:
        try:
            with _open_record_image(record) as image:
                image.verify()
            with _open_record_image(record) as image:
                widths.append(image.width); heights.append(image.height)
            valid += 1
        except (OSError, ValueError, zipfile.BadZipFile):
            pass
    return {"valid_image_count": valid, "record_count": len(records), "valid_image_fraction": valid / max(len(records), 1), "widths": widths, "heights": heights}


def _text_tool(context: ExecutionContext, step: AnalysisStep) -> dict[str, Any]:
    records = context.dataset.get("records", [])
    lengths = np.asarray([len(str(record.get("caption", "")).split()) for record in records], dtype=float)
    captions = [str(record.get("caption", "")) for record in records]
    return {"lengths": lengths.tolist(), "captions": captions, "empty_text_fraction": float(np.mean(lengths == 0)) if len(lengths) else 1.0, "mean_length": float(lengths.mean()) if len(lengths) else 0.0, "duplicate_fraction": 1 - len(set(captions)) / max(len(captions), 1)}


def _image_text_tool(context: ExecutionContext, step: AnalysisStep) -> dict[str, Any]:
    from PIL import Image
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    records = context.dataset.get("records", [])
    text = [record["caption"] for record in records]
    text_features = TfidfVectorizer(max_features=512).fit_transform(text).toarray() if any(text) else np.zeros((len(text), 1))
    image_features = []
    valid_records = []
    for record in records:
        try:
            with _open_record_image(record) as image:
                image_features.append(np.asarray(image.convert("L").resize((16, 16)), dtype=float).ravel() / 255.0)
            valid_records.append(record)
        except (OSError, ValueError, zipfile.BadZipFile):
            continue
    if not image_features:
        return {"matched_mean_similarity": None, "shuffled_mean_similarity": None, "matched_pairs": 0, "note": "No decodable image files were available."}
    image_matrix = np.asarray(image_features)
    text_matrix = text_features[: len(image_matrix)]
    # The descriptors are intentionally simple and descriptive, not clinical features.
    n = min(image_matrix.shape[1], text_matrix.shape[1])
    score = cosine_similarity(image_matrix[:, :n], text_matrix[:, :n])
    rng = np.random.default_rng(context.seed)
    shuffled = rng.permutation(len(image_matrix))
    matched = np.diag(score)
    mismatched = score[np.arange(len(score)), shuffled]
    top_k = min(int(step.parameters.get("top_k", 5)), len(score))
    ranked_candidates = np.argsort(-score, axis=1)
    matched_ranks = np.asarray([int(np.flatnonzero(ranked_candidates[index] == index)[0]) + 1 for index in range(len(score))])
    recall = float(np.mean(matched_ranks <= top_k))
    return {"matched_mean_similarity": float(matched.mean()), "shuffled_mean_similarity": float(mismatched.mean()), "retrieval_recall_at_k": recall, "matched_pairs": len(valid_records), "top_k": top_k}


def _figure_tool(context: ExecutionContext, step: AnalysisStep) -> dict[str, Any]:
    from .visualization import create_multiome_figure, create_roco_figure
    metrics = _collect_metrics(context)
    if context.profile.dataset_type == "multiome":
        reduced = _value(context, "reduced_embedding")
        labels = _value(context, "cluster_assignments")
        embedding = reduced.get("embedding") if isinstance(reduced, Mapping) else reduced
        labels = labels.get("labels") if isinstance(labels, Mapping) else labels
        association = _value(context, "cross_modal_association")
        figure = create_multiome_figure(context.output_dir, figure_id=step.step_id, metrics=metrics, embedding=embedding, labels=labels, association=association if isinstance(association, Mapping) else None)
    elif context.profile.dataset_type == "roco":
        lengths = _value(context, "lengths")
        quality = _value(context, "image_quality_summary")
        association = _value(context, "cross_modal_association")
        figure = create_roco_figure(context.output_dir, figure_id=step.step_id, metrics=metrics, caption_lengths=list(lengths) if lengths is not None else None, quality=quality if isinstance(quality, Mapping) else None, association=association if isinstance(association, Mapping) else None)
    else:
        raise ValueError(f"Unsupported visualization dataset type: {context.profile.dataset_type}")
    record = {"figure_id": step.step_id, "path": str(Path(figure["path"]).relative_to(context.output_dir)), "source_step": step.step_id, "kind": "scientific_diagnostics", "status": figure.get("status"), "panels": figure.get("panels", [])}
    context.figures.append(record)
    return record


IMPLEMENTATIONS = {
    "profile_dataset": _profile_tool,
    "missingness_summary": _missingness_tool,
    "validate_pairs_and_splits": _validate_pairs_tool,
    "rna_normalize": _rna_tool,
    "atac_tfidf_lsi": _atac_tool,
    "pca_reduce": _pca_tool,
    "clustering": _cluster_tool,
    "cluster_diagnostics": _cluster_diag_tool,
    "paired_projection_alignment": _paired_alignment_tool,
    "cross_modal_diagnostics": _cross_diag_tool,
    "group_comparison": _group_comparison_tool,
    "image_quality_summary": _image_quality_tool,
    "text_descriptive_analysis": _text_tool,
    "image_text_association": _image_text_tool,
    "visualization_summary": _figure_tool,
}


def _topological_steps(plan: AnalysisPlan) -> list[AnalysisStep]:
    steps = {step.step_id: step for step in plan.ordered_steps}
    ordered: list[AnalysisStep] = []
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(step_id: str):
        if step_id in visiting:
            raise ValueError(f"Cyclic dependency detected at {step_id}.")
        if step_id in visited:
            return
        if step_id not in steps:
            raise ValueError(f"Missing dependency step {step_id}.")
        visiting.add(step_id)
        for dep in steps[step_id].depends_on:
            visit(dep)
        visiting.remove(step_id); visited.add(step_id); ordered.append(steps[step_id])

    for step in plan.ordered_steps:
        visit(step.step_id)
    return ordered


def execute_plan(plan: AnalysisPlan, profile: DatasetProfile, dataset: Mapping[str, Any], output_dir: str | Path, *, seed: int = 2026, resources: ResourceConstraints | None = None) -> dict[str, Any]:
    budget = resources or plan.resource_budget
    validation = validate_plan(plan, profile, mode="execution")
    if not validation.planning_valid or not validation.executable_now:
        raise ValueError("Plan is not executable: " + "; ".join(issue.message for issue in validation.issues))
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    context = ExecutionContext(dict(dataset), profile, output, seed, budget)
    trace: list[dict[str, Any]] = []
    failed: set[str] = set()
    started = time.monotonic()
    for step in _topological_steps(plan):
        tool = get_tool(step.tool_id)
        if tool is None or tool.status is not ToolStatus.IMPLEMENTED or step.tool_id not in IMPLEMENTATIONS:
            trace.append({"step_id": step.step_id, "tool_id": step.tool_id, "status": "failed", "failure": "tool_not_implemented"}); failed.add(step.step_id); continue
        if any(dep in failed for dep in step.depends_on):
            trace.append({"step_id": step.step_id, "tool_id": step.tool_id, "status": "skipped", "failure": "upstream_step_failed"}); failed.add(step.step_id); continue
        if len(trace) >= budget.max_steps or time.monotonic() - started > budget.max_runtime_seconds:
            trace.append({"step_id": step.step_id, "tool_id": step.tool_id, "status": "skipped", "failure": "resource_budget_exceeded"}); failed.add(step.step_id); continue
        step_start = time.monotonic()
        try:
            result = IMPLEMENTATIONS[step.tool_id](context, step)
            if not isinstance(result, Mapping):
                raise TypeError("Tool implementation must return a mapping of artifacts.")
            for output_name in step.outputs:
                value = result.get(output_name, result)
                _record_artifact(context, step, output_name, value, output_name, {"tool_id": step.tool_id})
            # Keep named internal values available to downstream tools.
            for internal_name, value in result.items():
                if internal_name not in context.artifacts and internal_name in {"embedding", "embedding_input", "labels", "cross_modal_association", "cluster_assignments", "lengths"}:
                    context.artifacts[internal_name] = Artifact(internal_name, internal_name, value, step.step_id)
            trace.append({"step_id": step.step_id, "tool_id": step.tool_id, "status": "executed", "inputs": list(step.inputs), "parameters": dict(step.parameters), "outputs": list(step.outputs), "duration_seconds": time.monotonic() - step_start})
        except Exception as exc:
            trace.append({"step_id": step.step_id, "tool_id": step.tool_id, "status": "failed", "inputs": list(step.inputs), "parameters": dict(step.parameters), "duration_seconds": time.monotonic() - step_start, "failure": {"type": type(exc).__name__, "message": str(exc)}})
            failed.add(step.step_id)
    metrics = _collect_metrics(context)
    return {"trace": trace, "metrics": metrics, "figures": context.figures, "artifacts": {name: {"artifact_type": artifact.artifact_type, "producer_step": artifact.producer_step, "metadata": artifact.metadata} for name, artifact in context.artifacts.items()}, "context": context}


def _collect_metrics(context: ExecutionContext) -> dict[str, Any]:
    metrics: dict[str, Any] = {"seed": context.seed, "source": context.dataset.get("source"), "n_modalities": len(context.profile.modalities)}
    for artifact in context.artifacts.values():
        if isinstance(artifact.value, Mapping):
            for key in ("silhouette", "cluster_sizes", "paired_cosine_mean", "shuffled_cosine_mean", "paired_neighbor_accuracy", "retrieval_recall_at_k", "valid_image_fraction", "empty_text_fraction", "mean_length", "duplicate_fraction", "matched_mean_similarity", "shuffled_mean_similarity", "matched_pairs", "n_pairs", "effect_size_cohens_d", "p_value", "n_group_1", "n_group_2"):
                if key in artifact.value:
                    metrics[key] = jsonable(artifact.value[key])
    return metrics
