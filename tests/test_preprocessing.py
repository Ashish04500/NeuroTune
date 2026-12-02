"""Unit tests for NeuroTune P3.4 preprocessing using synthetic CSV fixtures."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ml.data.preprocessing import (
    load_and_validate_joined_records,
    run_preprocessing_pipeline,
)


def _write_synthetic_dataset(
    raw_dir: Path,
    *,
    n_rows: int = 40,
    mismatch_gad_score: bool = False,
    out_of_range_phq: bool = False,
    drop_last_phq_id: bool = False,
) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)

    gad_cols = ["export_id", "score"] + [
        f"question{i}" for i in range(1, 8)
    ] + [f"time{i}" for i in range(1, 8)]
    phq_cols = ["export_id", "score"] + [
        f"question{i}" for i in range(1, 10)
    ] + [f"time{i}" for i in range(1, 10)]

    with (raw_dir / "gad7.csv").open("w", encoding="utf-8", newline="") as fg, (
        raw_dir / "phq9.csv"
    ).open("w", encoding="utf-8", newline="") as fp:
        wg = csv.writer(fg)
        wp = csv.writer(fp)
        wg.writerow(gad_cols)
        wp.writerow(phq_cols)

        for idx in range(n_rows):
            eid = str(1000 + idx)
            # Include exact all-zero and duplicate patterns
            if idx < 10:
                g_items = [0] * 7
                p_items = [0] * 9
            elif idx < 15:
                g_items = [1, 1, 0, 0, 0, 0, 0]
                p_items = [1, 0, 0, 0, 0, 0, 0, 0, 1]
            else:
                g_items = rng.integers(0, 4, size=7).tolist()
                p_items = rng.integers(0, 4, size=9).tolist()

            if out_of_range_phq and idx == 0:
                p_items[0] = 4

            g_score = sum(g_items) + (1 if (mismatch_gad_score and idx == 0) else 0)
            p_score = sum(p_items)

            g_times = [round(float(t), 2) for t in rng.uniform(0.5, 5.0, size=7)]
            p_times = [round(float(t), 2) for t in rng.uniform(0.5, 5.0, size=9)]

            wg.writerow([eid, g_score, *g_items, *g_times])
            if not (drop_last_phq_id and idx == n_rows - 1):
                wp.writerow([eid, p_score, *p_items, *p_times])


def test_pipeline_outputs_splits_and_metadata_alignment(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    meta_path = tmp_path / "split_metadata.json"
    _write_synthetic_dataset(raw_dir, n_rows=40)

    summary = run_preprocessing_pipeline(
        raw_dir=raw_dir,
        processed_dir=proc_dir,
        split_metadata_path=meta_path,
    )

    assert summary["split_counts"] == {
        "total": 40,
        "train": 28,
        "val": 6,
        "test": 6,
    }
    assert summary["disjoint_participant_ids_verified"] is True
    assert summary["validation"]["gad7_score_discrepancies"] == 0
    assert summary["validation"]["phq9_score_discrepancies"] == 0
    assert summary["all_zero_distribution"]["overall"]["count"] == 10

    # Verify all 6 feature representations exist with exact shapes
    for name, cols in (
        ("F1_raw", 16),
        ("F1_std", 16),
        ("F2_raw", 15),
        ("F2_std", 15),
        ("F3_norm", 2),
        ("F3_std", 2),
    ):
        tr = np.load(proc_dir / f"{name}_train.npy")
        va = np.load(proc_dir / f"{name}_val.npy")
        te = np.load(proc_dir / f"{name}_test.npy")
        assert tr.shape == (28, cols)
        assert va.shape == (6, cols)
        assert te.shape == (6, cols)

    # Verify scaler fit-on-train-only statistics (train mean ~ 0, std ~ 1)
    f1_std_train = np.load(proc_dir / "F1_std_train.npy")
    assert np.allclose(f1_std_train.mean(axis=0), 0.0, atol=1e-7)
    assert np.allclose(f1_std_train.std(axis=0), 1.0, atol=1e-7)

    # Verify scaler_artifacts.json saved
    artifacts = json.loads((proc_dir / "scaler_artifacts.json").read_text(encoding="utf-8"))
    assert artifacts["config_version"] == "1.0.0"
    assert len(artifacts["scalers"]["F1_std"]["feature_names"]) == 16
    assert "DEP_09" not in artifacts["scalers"]["F2_std"]["feature_names"]

    # Verify metadata-to-feature row alignment & independent DEP_09 preservation
    meta = np.load(proc_dir / "posthoc_metadata.npz")
    train_idx = meta["train_idx"]
    f1_raw_train = np.load(proc_dir / "F1_raw_train.npy")
    assert np.array_equal(f1_raw_train[:, 15], meta["dep_09_raw"][train_idx])
    assert np.array_equal(f1_raw_train[:, :7].sum(axis=1), meta["gad7_totals"][train_idx])
    assert np.array_equal(f1_raw_train[:, 7:].sum(axis=1), meta["phq9_totals"][train_idx])


def test_reproducibility_with_seed_42(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    _write_synthetic_dataset(raw_dir, n_rows=40)

    out_a = tmp_path / "proc_a"
    out_b = tmp_path / "proc_b"
    run_preprocessing_pipeline(raw_dir=raw_dir, processed_dir=out_a, split_metadata_path=tmp_path / "a.json")
    run_preprocessing_pipeline(raw_dir=raw_dir, processed_dir=out_b, split_metadata_path=tmp_path / "b.json")

    assert np.array_equal(np.load(out_a / "F1_std_train.npy"), np.load(out_b / "F1_std_train.npy"))
    assert np.array_equal(np.load(out_a / "F2_raw_test.npy"), np.load(out_b / "F2_raw_test.npy"))


def test_validation_catches_bad_linkage_ranges_and_discrepancies(tmp_path: Path) -> None:
    bad_range = tmp_path / "bad_range"
    _write_synthetic_dataset(bad_range, n_rows=10, out_of_range_phq=True)
    with pytest.raises(ValueError, match="Out-of-range"):
        load_and_validate_joined_records(bad_range)

    bad_link = tmp_path / "bad_link"
    _write_synthetic_dataset(bad_link, n_rows=10, drop_last_phq_id=True)
    with pytest.raises(ValueError, match="One-to-one export_id linkage failed"):
        load_and_validate_joined_records(bad_link)

    mismatch = tmp_path / "mismatch"
    _write_synthetic_dataset(mismatch, n_rows=10, mismatch_gad_score=True)
    bundle = load_and_validate_joined_records(mismatch)
    assert bundle["validation"]["gad7_score_discrepancies"] == 1


def test_raw_and_processed_data_excluded_from_git() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for path_to_check in (
        "ml/data/raw/xinxiang/gad7.csv",
        "ml/data/processed/xinxiang_clustering/F1_raw_train.npy",
        "ml/data/processed/xinxiang_clustering/posthoc_metadata.npz",
    ):
        proc = subprocess.run(
            ["git", "check-ignore", "-q", path_to_check],
            cwd=repo_root,
            check=False,
        )
        assert proc.returncode == 0, f"{path_to_check} is not ignored by Git!"
