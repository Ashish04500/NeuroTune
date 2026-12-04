"""Evaluation, stability, and post-hoc cluster profiling utilities (P3.5)."""

from __future__ import annotations

import time
from collections import Counter
from itertools import combinations
from typing import Any

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def compute_clustering_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    *,
    silhouette_sample_size: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute internal clustering metrics and cluster size distributions."""
    n_rows = int(X.shape[0])
    unique_labels, counts = np.unique(labels, return_counts=True)
    n_active = int(len(unique_labels))

    cluster_sizes = {
        f"Cluster {int(lbl)}": {
            "count": int(cnt),
            "percentage": round((int(cnt) / n_rows) * 100.0, 2) if n_rows > 0 else 0.0,
        }
        for lbl, cnt in zip(unique_labels, counts, strict=True)
    }
    min_share_pct = (
        round((int(counts.min()) / n_rows) * 100.0, 2) if n_rows > 0 else 0.0
    )

    if n_active < 2 or n_active >= n_rows:
        return {
            "n_samples": n_rows,
            "n_active_clusters": n_active,
            "silhouette": None,
            "davies_bouldin": None,
            "calinski_harabasz": None,
            "min_cluster_share_pct": min_share_pct,
            "cluster_sizes": cluster_sizes,
        }

    sil_val = float(
        silhouette_score(
            X,
            labels,
            sample_size=(
                min(silhouette_sample_size, n_rows)
                if silhouette_sample_size is not None
                else None
            ),
            random_state=seed,
        )
    )
    dbi_val = float(davies_bouldin_score(X, labels))
    chi_val = float(calinski_harabasz_score(X, labels))

    return {
        "n_samples": n_rows,
        "n_active_clusters": n_active,
        "silhouette": round(sil_val, 4),
        "davies_bouldin": round(dbi_val, 4),
        "calinski_harabasz": round(chi_val, 2),
        "min_cluster_share_pct": min_share_pct,
        "cluster_sizes": cluster_sizes,
    }


def compute_pairwise_ari(seed_labels: dict[int, np.ndarray]) -> dict[str, Any]:
    """Compute min, mean, and max pairwise Adjusted Rand Index across seeds."""
    seeds = sorted(seed_labels)
    aris = [
        float(adjusted_rand_score(seed_labels[s1], seed_labels[s2]))
        for s1, s2 in combinations(seeds, 2)
    ]
    return {
        "seeds": seeds,
        "n_pairs": len(aris),
        "min_ari": round(min(aris), 4),
        "mean_ari": round(float(np.mean(aris)), 4),
        "max_ari": round(max(aris), 4),
        "pairwise_values": [round(a, 4) for a in aris],
    }


def evaluate_nonzero_subset(
    X_val: np.ndarray,
    labels_val: np.ndarray,
    f1_raw_val: np.ndarray,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute validation metrics on the non-zero 16-item subset where valid."""
    nonzero_mask = ~np.all(f1_raw_val == 0, axis=1)
    X_nz = X_val[nonzero_mask]
    labels_nz = labels_val[nonzero_mask]
    return compute_clustering_metrics(X_nz, labels_nz, seed=seed)


def evaluate_seen_vs_unseen_patterns(
    X_val: np.ndarray,
    labels_val: np.ndarray,
    f1_raw_train: np.ndarray,
    f1_raw_val: np.ndarray,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate validation metrics separately on seen vs unseen 16-item vectors."""
    train_patterns = {tuple(int(x) for x in row) for row in f1_raw_train}
    seen_mask = np.asarray(
        [tuple(int(x) for x in row) in train_patterns for row in f1_raw_val],
        dtype=bool,
    )
    unseen_mask = ~seen_mask

    return {
        "seen": compute_clustering_metrics(
            X_val[seen_mask], labels_val[seen_mask], seed=seed
        ),
        "unseen": compute_clustering_metrics(
            X_val[unseen_mask], labels_val[unseen_mask], seed=seed
        ),
    }


def profile_clusters_posthoc(
    labels: np.ndarray,
    f1_raw: np.ndarray,
    gad7_totals: np.ndarray,
    phq9_totals: np.ndarray,
    gad7_bands: np.ndarray,
    phq9_bands: np.ndarray,
    dep_09_raw: np.ndarray,
    item_names: list[str],
) -> dict[str, Any]:
    """Generate neutral post-hoc cluster profiles without diagnostic claims."""
    n_total = int(len(labels))
    profiles: dict[str, Any] = {}

    for lbl in sorted(int(x) for x in np.unique(labels)):
        mask = labels == lbl
        cnt = int(np.sum(mask))
        sub_f1 = f1_raw[mask]
        sub_gad = gad7_totals[mask]
        sub_phq = phq9_totals[mask]
        sub_dep09 = dep_09_raw[mask]

        all_zero_cnt = int(np.sum(np.all(sub_f1 == 0, axis=1)))
        item_means = {
            name: round(float(val), 3)
            for name, val in zip(item_names, sub_f1.mean(axis=0), strict=True)
        }

        gad_band_counts = dict(Counter(gad7_bands[mask].tolist()))
        phq_band_counts = dict(Counter(phq9_bands[mask].tolist()))

        profiles[f"Cluster {lbl}"] = {
            "count": cnt,
            "percentage": round((cnt / n_total) * 100.0, 2) if n_total > 0 else 0.0,
            "all_zero_count": all_zero_cnt,
            "all_zero_pct": round((all_zero_cnt / cnt) * 100.0, 2) if cnt > 0 else 0.0,
            "gad7_mean": round(float(np.mean(sub_gad)), 2),
            "gad7_median": float(np.median(sub_gad)),
            "gad7_std": round(float(np.std(sub_gad)), 2),
            "phq9_mean": round(float(np.mean(sub_phq)), 2),
            "phq9_median": float(np.median(sub_phq)),
            "phq9_std": round(float(np.std(sub_phq)), 2),
            "within_cluster_mean_item_std": round(
                float(np.mean(np.std(sub_f1, axis=0))), 3
            ),
            "dep_09_positive_count": int(np.sum(sub_dep09 >= 1)),
            "dep_09_positive_pct": round(
                (int(np.sum(sub_dep09 >= 1)) / cnt) * 100.0, 2
            )
            if cnt > 0
            else 0.0,
            "gad7_band_distribution": gad_band_counts,
            "phq9_band_distribution": phq_band_counts,
            "mean_item_responses": item_means,
        }

    return profiles


def quantify_within_band_differentiation(
    item_labels: np.ndarray,
    f3_labels: np.ndarray,
    gad7_bands: np.ndarray,
    phq9_bands: np.ndarray,
) -> dict[str, Any]:
    """Compare item-level clusters vs F3 aggregate-score clusters within severity bands."""
    ari_item_vs_f3 = round(float(adjusted_rand_score(item_labels, f3_labels)), 4)

    band_pairs = [
        f"{g} | {p}" for g, p in zip(gad7_bands.tolist(), phq9_bands.tolist(), strict=True)
    ]
    pair_counts = Counter(band_pairs)
    multi_cluster_bands: dict[str, dict[str, int]] = {}

    for band_pair, total_cnt in pair_counts.items():
        if total_cnt < 25:
            continue
        mask = np.asarray([bp == band_pair for bp in band_pairs], dtype=bool)
        dist = Counter(f"Cluster {int(lbl)}" for lbl in item_labels[mask].tolist())
        if len(dist) > 1:
            multi_cluster_bands[band_pair] = dict(dist)

    return {
        "ari_item_vs_f3_baseline": ari_item_vs_f3,
        "severity_band_pairs_split_across_multiple_item_clusters": multi_cluster_bands,
    }


def timed_predict(model: Any, X: np.ndarray) -> tuple[np.ndarray, float]:
    """Run model.predict(X) and return (labels, elapsed_seconds)."""
    t0 = time.perf_counter()
    labels = model.predict(X)
    return labels, round(time.perf_counter() - t0, 4)
