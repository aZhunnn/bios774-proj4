"""Capability-constrained catalog for scientific analysis planning."""

from __future__ import annotations

from typing import Iterable

from .contracts import ParameterSpec, ToolSpec, ToolStatus


def _p(name: str, value_type: str, default=None, minimum=None, maximum=None, choices=(), required=False) -> ParameterSpec:
    return ParameterSpec(name, value_type, default, minimum, maximum, tuple(choices), required)


TOOL_CATALOG: tuple[ToolSpec, ...] = (
    ToolSpec("profile_dataset", "Summarize dimensions, IDs, missingness, sparsity, and metadata availability.", ("image", "text", "scrna", "scatac", "numeric"), (), (), (), (), {"memory_gb": 0.5, "runtime_seconds": 10}, ("dataset_profile",), ("missingness_summary", "pca_reduce", "atac_tfidf_lsi"), ("profile_complete",), ToolStatus.IMPLEMENTED),
    ToolSpec("missingness_summary", "Quantify missing values and missing observations by modality.", ("image", "text", "scrna", "scatac", "numeric"), (), ("dataset_profile",), (), (), {"memory_gb": 0.5, "runtime_seconds": 10}, ("missingness_summary",), ("rna_normalize", "atac_tfidf_lsi", "text_descriptive_analysis"), ("missing_fraction",), ToolStatus.IMPLEMENTED),
    ToolSpec("validate_pairs_and_splits", "Verify shared identifiers, duplicate IDs, and split isolation.", ("image", "text", "scrna", "scatac"), ("sample_ids",), ("dataset_profile",), (), ("Pairing must be exact for paired methods.",), {"memory_gb": 0.5, "runtime_seconds": 10}, ("pairing_validation",), (), ("pairing_status",), ToolStatus.IMPLEMENTED),
    ToolSpec("rna_normalize", "Normalize RNA counts and select bounded informative features.", ("scrna",), ("sample_ids",), ("dataset_profile",), (_p("max_features", "integer", 2000, 1, 100000),), ("Input is nonnegative count-like data.",), {"memory_gb": 1.0, "runtime_seconds": 20}, ("rna_embedding",), ("library_size_qc",), ("library_size_qc",), ToolStatus.IMPLEMENTED),
    ToolSpec("atac_tfidf_lsi", "Apply TF-IDF and truncated SVD/LSI to sparse ATAC measurements.", ("scatac",), ("sample_ids",), ("dataset_profile",), (_p("n_components", "integer", 16, 2, 256),), ("Input is sparse nonnegative accessibility data.",), {"memory_gb": 1.0, "runtime_seconds": 30}, ("atac_embedding",), ("paired_projection_alignment", "clustering"), ("explained_variance_or_singular_values",), ToolStatus.IMPLEMENTED),
    ToolSpec("image_quality_summary", "Summarize image readability, dimensions, and missing/corrupt records.", ("image",), (), ("dataset_profile",), (), (), {"memory_gb": 1.0, "runtime_seconds": 60}, ("image_quality_summary",), ("image_text_association",), ("valid_image_fraction",), ToolStatus.IMPLEMENTED),
    ToolSpec("text_descriptive_analysis", "Summarize caption length, emptiness, duplication, and vocabulary.", ("text",), (), ("dataset_profile",), (_p("max_documents", "integer", 10000, 1, 1000000),), (), {"memory_gb": 1.0, "runtime_seconds": 60}, ("text_summary",), ("image_text_association",), ("empty_text_fraction", "length_summary"), ToolStatus.IMPLEMENTED),
    ToolSpec("pca_reduce", "Reduce dense numeric or RNA representations with PCA.", ("numeric", "scrna"), (), ("dataset_profile",), (_p("n_components", "integer", 16, 2, 512),), ("Feature matrix is numeric and fits the resource budget.",), {"memory_gb": 1.0, "runtime_seconds": 30}, ("reduced_embedding",), ("clustering", "cross_modal_association"), ("explained_variance",), ToolStatus.IMPLEMENTED),
    ToolSpec("svd_reduce", "Reduce sparse text or feature matrices with truncated SVD.", ("text", "scatac"), (), ("dataset_profile",), (_p("n_components", "integer", 16, 2, 512),), ("Input remains sparse.",), {"memory_gb": 1.0, "runtime_seconds": 30}, ("reduced_embedding",), ("clustering", "cross_modal_association"), ("explained_variance",), ToolStatus.PLANNED),
    ToolSpec("clustering", "Identify exploratory groups in a validated embedding.", ("numeric", "scrna", "scatac"), (), ("reduced_embedding",), (_p("n_clusters", "integer", 3, 2, 100),), ("Clusters are exploratory and require stability diagnostics.",), {"memory_gb": 0.5, "runtime_seconds": 30}, ("cluster_assignments",), ("cluster_diagnostics",), ("silhouette", "stability"), ToolStatus.IMPLEMENTED),
    ToolSpec("paired_projection_alignment", "Measure RNA/ATAC shared-space concordance using paired observations.", ("scrna", "scatac"), ("sample_ids",), ("rna_embedding", "atac_embedding"), (_p("n_neighbors", "integer", 5, 1, 100),), ("Exact pairing is required.",), {"memory_gb": 1.0, "runtime_seconds": 30}, ("cross_modal_association",), ("cross_modal_diagnostics",), ("cross_modal_neighbor_accuracy",), ToolStatus.IMPLEMENTED),
    ToolSpec("image_text_association", "Assess paired image/text association using bounded shared representations.", ("image", "text"), ("sample_ids",), ("image_quality_summary", "text_summary"), (_p("top_k", "integer", 5, 1, 100),), ("Exact pairing is required.",), {"memory_gb": 1.0, "runtime_seconds": 30}, ("cross_modal_association",), ("cross_modal_diagnostics",), ("retrieval_recall_at_k",), ToolStatus.IMPLEMENTED),
    ToolSpec("group_comparison", "Compare measurements across explicitly supplied groups.", ("numeric", "scrna", "scatac"), ("labels",), ("dataset_profile",), (_p("test", "string", "permutation", choices=("permutation", "welch_t")),), ("Grouping labels and independent observations must be available.",), {"memory_gb": 1.0, "runtime_seconds": 120}, ("group_comparison_results",), ("comparison_diagnostics",), ("effect_size", "multiple_testing_adjusted_pvalue"), ToolStatus.IMPLEMENTED),
    ToolSpec("cluster_diagnostics", "Evaluate cluster separation and stability without claiming biological truth.", ("numeric", "scrna", "scatac"), (), ("cluster_assignments",), (), (), {"memory_gb": 1.0, "runtime_seconds": 60}, ("cluster_diagnostics",), (), ("silhouette", "stability"), ToolStatus.IMPLEMENTED),
    ToolSpec("cross_modal_diagnostics", "Evaluate cross-modal association with held-out or permutation diagnostics.", ("image", "text", "scrna", "scatac"), (), ("cross_modal_association",), (), (), {"memory_gb": 1.0, "runtime_seconds": 60}, ("cross_modal_diagnostics",), (), ("association_score", "null_comparison"), ToolStatus.IMPLEMENTED),
    ToolSpec("visualization_summary", "Create evidence-linked figures from recorded profile or diagnostic artifacts.", ("image", "text", "scrna", "scatac", "numeric"), (), ("dataset_profile",), (_p("figure_kind", "string", "profile", choices=("profile", "embedding", "diagnostic")),), (), {"memory_gb": 1.0, "runtime_seconds": 30}, ("figure",), (), ("figure_created",), ToolStatus.IMPLEMENTED),
    ToolSpec("report_summary", "Assemble a methods and limitations summary from recorded planning artifacts.", ("image", "text", "scrna", "scatac", "numeric"), (), ("analysis_plan", "plan_validation"), (), (), {"memory_gb": 0.5, "runtime_seconds": 10}, ("methods_summary",), (), ("provenance_complete",), ToolStatus.PLANNED),
)

TOOL_REGISTRY = {tool.tool_id: tool for tool in TOOL_CATALOG}


def get_tool(tool_id: str) -> ToolSpec | None:
    return TOOL_REGISTRY.get(tool_id)


def available_tools(*, modalities: Iterable[str] = (), include_planned: bool = True) -> tuple[ToolSpec, ...]:
    wanted = set(modalities)
    return tuple(tool for tool in TOOL_CATALOG if (include_planned or tool.status is ToolStatus.IMPLEMENTED) and (not wanted or wanted.intersection(tool.supported_modalities)))


def catalog_dict() -> list[dict]:
    return [tool.to_dict() for tool in TOOL_CATALOG]
