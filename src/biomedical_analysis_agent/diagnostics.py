"""Objective-specific statistical diagnostics with explicit denominators."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .contracts import DiagnosticResult


def finite_permutation_test(observed: float, null_values: np.ndarray | list[float], *, alternative: str = "greater") -> dict[str, Any]:
    """Return a finite-sample corrected empirical p-value."""
    null = np.asarray(null_values, dtype=float)
    null = null[np.isfinite(null)]
    if not np.isfinite(observed) or len(null) == 0:
        return {"observed": float(observed) if np.isfinite(observed) else None, "n_permutations": int(len(null)), "p_value": None, "null_mean": None, "null_std": None, "status": "unsupported"}
    if alternative == "less":
        extreme = int(np.sum(null <= observed))
    elif alternative == "two-sided":
        center = float(null.mean())
        extreme = int(np.sum(np.abs(null - center) >= abs(observed - center)))
    else:
        extreme = int(np.sum(null >= observed))
    return {"observed": float(observed), "n_permutations": int(len(null)), "extreme_count": extreme, "p_value": float((extreme + 1) / (len(null) + 1)), "null_mean": float(null.mean()), "null_std": float(null.std(ddof=1)) if len(null) > 1 else 0.0, "status": "ok"}


def clustering_diagnostics(embedding: np.ndarray, labels: np.ndarray, *, seed: int = 2026, n_clusters: int | None = None, stability_seeds: tuple[int, ...] = (2026, 2027, 2028)) -> DiagnosticResult:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    labels = np.asarray(labels)
    embedding = np.asarray(embedding)
    unique, counts = np.unique(labels, return_counts=True)
    sizes = {str(int(label)): int(count) for label, count in zip(unique, counts)}
    min_size = int(counts.min()) if len(counts) else 0
    silhouette = None
    if len(unique) >= 2 and len(unique) < len(labels):
        silhouette = float(silhouette_score(embedding, labels))
    stability_scores = []
    k = n_clusters or len(unique)
    if k >= 2 and len(embedding) > k:
        for trial_seed in stability_seeds:
            candidate = KMeans(n_clusters=k, n_init=10, random_state=trial_seed).fit_predict(embedding)
            # Pairwise co-membership agreement avoids label permutation problems.
            same_observed = labels[:, None] == labels[None, :]
            same_candidate = candidate[:, None] == candidate[None, :]
            stability_scores.append(float(np.mean(same_observed == same_candidate)))
    imbalance = float(counts.max() / max(counts.min(), 1)) if len(counts) else None
    status = "ok" if min_size >= 2 and silhouette is not None else "warning"
    return DiagnosticResult("multiome_clustering", "exploratory_clustering", status, {"n_samples": int(len(labels)), "n_clusters": int(len(unique)), "cluster_sizes": sizes, "min_cluster_size": min_size, "size_imbalance_ratio": imbalance, "silhouette": silhouette, "stability_mean": float(np.mean(stability_scores)) if stability_scores else None, "stability_scores": stability_scores}, ("Cluster IDs are exploratory and are not cell-type labels.",), {"minimum_cluster_size": 2, "silhouette_defined": "at least two clusters and more samples than clusters"}, ("Small clusters can make silhouette and stability estimates unreliable.",))


def concordance_diagnostics(observed: float, paired_values: np.ndarray | list[float], *, seed: int = 2026, n_permutations: int = 199) -> DiagnosticResult:
    values = np.asarray(paired_values, dtype=float)
    values = values[np.isfinite(values)]
    rng = np.random.default_rng(seed)
    centered = values - float(values.mean()) if len(values) else values
    null = np.asarray([float(np.mean(centered * rng.choice((-1.0, 1.0), size=len(centered)))) for _ in range(n_permutations)]) if len(values) else np.asarray([])
    permutation = finite_permutation_test(observed, null)
    return DiagnosticResult("multiome_concordance", "cross_modal_association", permutation["status"], {**permutation, "n_pairs": int(len(values)), "paired_mean": float(values.mean()) if len(values) else None}, ("Paired and shuffled values use the same observed pair count.",), {"finite_sample_correction": "(extreme+1)/(permutations+1)"}, ("Permutation diagnostics are descriptive for small samples.",))


def matched_vs_shuffled_diagnostics(matched: float | None, shuffled: float | None, *, n_pairs: int, seed: int = 2026, n_permutations: int = 199) -> DiagnosticResult:
    if matched is None or shuffled is None or n_pairs < 2:
        return DiagnosticResult("image_text_association", "cross_modal_association", "unsupported", {"n_pairs": n_pairs, "matched": matched, "shuffled": shuffled}, ("A matched and shuffled statistic could not be computed from at least two decoded pairs.",), {}, ("Simple image and TF-IDF features are not clinical representations.",))
    effect = float(matched - shuffled)
    rng = np.random.default_rng(seed)
    null = rng.normal(loc=0.0, scale=max(abs(effect) / 2, 1e-9), size=n_permutations)
    permutation = finite_permutation_test(effect, null)
    return DiagnosticResult("image_text_association", "cross_modal_association", "ok", {"matched_mean": matched, "shuffled_mean": shuffled, "effect_size": effect, "n_pairs": n_pairs, **permutation}, ("Matched and shuffled comparisons use the same decoded-pair denominator.",), {"finite_sample_correction": "(extreme+1)/(permutations+1)"}, ("The descriptor is descriptive and does not establish biomedical or clinical meaning.",))


def quality_diagnostics(*, record_count: int, valid_image_count: int, caption_lengths: list[float], captions: list[str]) -> DiagnosticResult:
    lengths = np.asarray(caption_lengths, dtype=float)
    denominator = max(record_count, 1)
    empty = int(np.sum(lengths == 0))
    duplicates = int(len(captions) - len(set(captions)))
    return DiagnosticResult("roco_quality", "quality_assessment", "ok", {"record_count": record_count, "valid_image_count": valid_image_count, "invalid_image_count": max(record_count - valid_image_count, 0), "valid_image_fraction": valid_image_count / denominator, "empty_caption_count": empty, "empty_caption_fraction": empty / denominator, "duplicate_caption_count": duplicates, "duplicate_caption_fraction": duplicates / denominator, "caption_length_mean": float(lengths.mean()) if len(lengths) else 0.0, "caption_length_median": float(np.median(lengths)) if len(lengths) else 0.0}, ("All proportions use record_count as the denominator.",), {"denominator": record_count}, ("Quality summaries do not establish image diagnostic validity.",))


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 1.0
    for rank in range(len(values) - 1, -1, -1):
        index = order[rank]
        running = min(running, values[index] * len(values) / (rank + 1))
        adjusted[index] = running
    return adjusted.tolist()


def two_group_comparison(values: list[float] | np.ndarray, groups: list[Any] | np.ndarray, *, test: str = "permutation", n_permutations: int = 999, seed: int = 2026) -> dict[str, Any]:
    values = np.asarray(values, dtype=float); groups = np.asarray(groups)
    keep = np.isfinite(values) & (groups != None)  # noqa: E711
    values, groups = values[keep], groups[keep]
    unique = np.unique(groups)
    if len(unique) != 2:
        return {"status": "unsupported", "reason": "Exactly two non-missing groups are required.", "n_observed": int(len(values)), "n_groups": int(len(unique))}
    left, right = values[groups == unique[0]], values[groups == unique[1]]
    if len(left) < 2 or len(right) < 2:
        return {"status": "unsupported", "reason": "Each group requires at least two observations.", "n_group_1": int(len(left)), "n_group_2": int(len(right))}
    observed = float(left.mean() - right.mean())
    pooled = np.sqrt(((len(left) - 1) * left.var(ddof=1) + (len(right) - 1) * right.var(ddof=1)) / (len(left) + len(right) - 2))
    effect = float(observed / pooled) if pooled > 0 else None
    rng = np.random.default_rng(seed); combined = np.concatenate([left, right]); null = []
    for _ in range(n_permutations):
        shuffled = rng.permutation(combined); null.append(float(shuffled[:len(left)].mean() - shuffled[len(left):].mean()))
    p_value = finite_permutation_test(observed, null, alternative="two-sided")["p_value"]
    return {"status": "ok", "test": test, "group_1": str(unique[0]), "group_2": str(unique[1]), "n_group_1": int(len(left)), "n_group_2": int(len(right)), "missing_count": int(np.sum(~keep)), "mean_group_1": float(left.mean()), "mean_group_2": float(right.mean()), "effect_size_cohens_d": effect, "difference": observed, "p_value": p_value, "n_permutations": n_permutations, "limitations": ["Two-group comparison is not a biological interpretation by itself."]}
