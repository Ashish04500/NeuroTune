"""Unit tests for NeuroTune P3.5 clustering and evaluation (synthetic fixtures)."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import joblib
import numpy as np

from ml.data.preprocessing import run_preprocessing_pipeline
from ml.emotion.train import run_clustering_pipeline
from ml.evaluation import (
    compute_clustering_metrics,
    compute_pairwise_ari,
    evaluate_nonzero_subset,
    evaluate_seen_vs_unseen_patterns,
)


def _write_synthetic_raw(raw_dir: Path, n_rows: int = 90) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(77)

    gad_cols = ["export_id", "score"] + [f"question{i}" for i in range(1, 8)] + [
        f"time{i}" for i in range(1, 8)
    ]
    phq_cols = ["export_id", "score"] + [f"question{i}" for i in range(1, 10)] + [
        f"time{i}" for i in range(1, 10)
    ]

    with (raw_dir / "gad7.csv").open("w", encoding="utf-8", newline="") as fg, (
        raw_dir / "phq9.csv"
    ).open("w", encoding="utf-8", newline="") as fp:
        wg = csv.writer(fg)
        wp = csv.writer(fp)
        wg.writerow(gad_cols)
        wp.writerow(phq_cols)

        for idx in range(n_rows):
            eid = str(2000 + idx)
            if idx < 30:
                g_items = [0] * 7
                p_items = [0] * 9
            elif idx < 60:
                g_items = [1, 1, 1, 0, 0, 0, 0]
                p_items = [1, 1, 1, 1, 0, 0, 0, 0, 0]
            else:
                g_items = [2, 2, 2, 2, 1, 1, 0]
                p_items = [2, 2, 2, 2, 2, 1, 1, 0, int(rng.integers(0, 2))]

            wg.writerow([eid, sum(g_items), *g_items, *([1.0] * 7)])
            wp.writerow([eid, sum(p_items), *p_items, *([1.0] * 9)])


def test_end_to_end_clustering_pipeline_on_synthetic_data(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    split_meta = tmp_path / "split_metadata.json"
    comp_json = tmp_path / "clustering_comparison.json"

    _write_synthetic_raw(raw_dir, n_rows=90)
    run_preprocessing_pipeline(
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        split_metadata_path=split_meta,
    )

    small_cfg_path = tmp_path / "clustering_config.json"
    small_cfg = {
        "experiment_version": "1.0.0-test",
        "dataset_version": "synthetic-test",
        "feature_spaces": ["F1_raw", "F1_std", "F2_raw", "F2_std", "F3_norm", "F3_std"],
        "algorithms": ["kmeans", "gmm_diag"],
        "cluster_counts": [2, 3],
        "primary_seed": 42,
        "stability_seeds": [42, 7],
        "kmeans_params": {"n_init": 5, "max_iter": 100},
        "gmm_diag_params": {"covariance_type": "diag", "reg_covar": 1e-4, "n_init": 2, "max_iter": 100},
        "gmm_full_params": {"covariance_type": "full", "reg_covar": 1e-4, "n_init": 2, "max_iter": 100},
        "train_silhouette_sample_size": 50,
        "provisional_selection_criteria": {"min_cluster_share_pct": 2.0, "min_mean_pairwise_ari": 0.85},
    }
    small_cfg_path.write_text(json.dumps(small_cfg), encoding="utf-8")

    result = run_clustering_pipeline(
        processed_dir=proc_dir,
        models_dir=models_dir,
        clustering_config_path=small_cfg_path,
        output_json_path=comp_json,
    )

    assert result["baseline_counts"] == {"total": 24, "success": 24, "failed": 0}
    assert (models_dir / "clustering_model_v1.joblib").exists()
    assert (models_dir / "clustering_model_v1_metadata.json").exists()

    model = joblib.load(models_dir / "clustering_model_v1.joblib")
    meta = json.loads((models_dir / "clustering_model_v1_metadata.json").read_text(encoding="utf-8"))
    assert meta["model_version"] == "1.0.0"
    assert "DEP_09" in meta["safety_disclaimer"]

    X_test = np.load(proc_dir / f"{meta['feature_space']}_test.npy")
    preds = model.predict(X_test)
    assert preds.shape == (X_test.shape[0],)


def test_evaluation_helpers_stability_nonzero_and_seen_unseen() -> None:
    X = np.array([[0, 0], [0, 0], [2, 2], [2, 2], [3, 3]], dtype=np.float64)
    labels_a = np.array([0, 0, 1, 1, 1])
    labels_b = np.array([1, 1, 0, 0, 0])

    metrics = compute_clustering_metrics(X, labels_a, seed=42)
    assert metrics["n_active_clusters"] == 2
    assert metrics["silhouette"] is not None

    ari = compute_pairwise_ari({42: labels_a, 7: labels_b})
    assert ari["min_ari"] == 1.0
    assert ari["mean_ari"] == 1.0

    # Non-zero subset has only 1 active cluster -> metrics gracefully None
    nz = evaluate_nonzero_subset(X, labels_a, X, seed=42)
    assert nz["n_samples"] == 3
    assert nz["n_active_clusters"] == 1
    assert nz["silhouette"] is None

    seen_unseen = evaluate_seen_vs_unseen_patterns(
        X, labels_a, np.array([[0, 0], [2, 2]]), X, seed=42
    )
    assert seen_unseen["seen"]["n_samples"] == 4
    assert seen_unseen["unseen"]["n_samples"] == 1


def test_models_directory_excluded_from_git() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for artifact in (
        "ml/models/clustering_model_v1.joblib",
        "ml/models/clustering_model_v1_metadata.json",
    ):
        proc = subprocess.run(
            ["git", "check-ignore", "-q", artifact],
            cwd=repo_root,
            check=False,
        )
        assert proc.returncode == 0, f"{artifact} is not ignored by Git!"
