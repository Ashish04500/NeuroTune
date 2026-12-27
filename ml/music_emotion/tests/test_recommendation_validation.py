"""Unit tests for Phase 5 Step 5 recommendation validation and feedback integrity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.music_emotion.feedback import load_music_feedback, record_music_feedback
from ml.music_emotion.recommend import recommend_music
from ml.music_emotion.validate_recommendations import (
    compute_average_pairwise_l1_distance,
    run_recommendation_validation,
    validate_diversity_tradeoff,
    validate_target_sensitivity,
    verify_ranking_correctness,
)


def _make_synthetic_catalog() -> pd.DataFrame:
    # Balanced grid across all 4 quadrants + dense cluster near (0.35, -0.25)
    rows = [
        {"song_id": 1, "predicted_valence": 0.60, "predicted_arousal": 0.60},
        {"song_id": 2, "predicted_valence": 0.55, "predicted_arousal": 0.50},
        {"song_id": 3, "predicted_valence": 0.60, "predicted_arousal": -0.60},
        {"song_id": 4, "predicted_valence": 0.55, "predicted_arousal": -0.50},
        {"song_id": 5, "predicted_valence": -0.60, "predicted_arousal": 0.60},
        {"song_id": 6, "predicted_valence": -0.55, "predicted_arousal": 0.50},
        {"song_id": 7, "predicted_valence": -0.60, "predicted_arousal": -0.60},
        {"song_id": 8, "predicted_valence": -0.55, "predicted_arousal": -0.50},
        {"song_id": 9, "predicted_valence": 0.35, "predicted_arousal": -0.25},
        {"song_id": 10, "predicted_valence": 0.35, "predicted_arousal": -0.24},
        {"song_id": 11, "predicted_valence": 0.34, "predicted_arousal": -0.25},
        {"song_id": 12, "predicted_valence": 0.10, "predicted_arousal": 0.10},
    ]
    return pd.DataFrame(rows)


def test_independent_ranking_correctness_and_invalid_inputs() -> None:
    cat = _make_synthetic_catalog()
    check = verify_ranking_correctness(
        cat,
        target_valence=0.35,
        target_arousal=-0.25,
        valence_weight=0.7,
        arousal_weight=0.3,
        top_n=5,
    )
    assert check["all_checks_passed"] is True

    # Invalid mode, top_n, targets, weights
    with pytest.raises(ValueError, match="Unsupported mode"):
        recommend_music(target_valence=0.0, target_arousal=0.0, mode="invalid", catalog_df=cat)
    with pytest.raises(ValueError, match="top_n"):
        recommend_music(target_valence=0.0, target_arousal=0.0, top_n=0, catalog_df=cat)
    with pytest.raises(ValueError, match="exceed catalogue size"):
        recommend_music(target_valence=0.0, target_arousal=0.0, top_n=99, catalog_df=cat)
    with pytest.raises(ValueError, match="target_valence"):
        recommend_music(target_valence=float("nan"), target_arousal=0.0, catalog_df=cat)
    with pytest.raises(ValueError, match="sum to 1.0"):
        recommend_music(
            target_valence=0.0,
            target_arousal=0.0,
            valence_weight=0.4,
            arousal_weight=0.4,
            catalog_df=cat,
        )


def test_target_sensitivity_and_diversity_tradeoff(tmp_path: Path) -> None:
    cat = _make_synthetic_catalog()
    cat_path = tmp_path / "catalog.csv"
    out_dir = tmp_path / "validation_out"
    cat.to_csv(cat_path, index=False)

    target_df, target_summary = validate_target_sensitivity(cat, top_n=2)
    assert len(target_df) == 8
    assert target_summary["profiles"]["pos_pos"]["song_ids"] == [1, 2]
    assert target_summary["profiles"]["neg_neg"]["song_ids"] == [7, 8]
    assert target_summary["pairwise_overlap"]["pos_pos__vs__neg_neg"]["overlap_count"] == 0

    div_df, _ = validate_diversity_tradeoff(
        cat,
        top_n=4,
        profiles={"cluster_target": (0.35, -0.25)},
    )
    d0 = div_df.loc[div_df["diversity_strength"] == 0.0].iloc[0]
    d1 = div_df.loc[div_df["diversity_strength"] == 1.0].iloc[0]
    assert d1["avg_pairwise_l1_distance"] >= d0["avg_pairwise_l1_distance"]
    assert d1["avg_relevance_score"] <= d0["avg_relevance_score"]

    report = run_recommendation_validation(catalog_path=cat_path, output_dir=out_dir, top_n=3)
    assert (out_dir / "validation_report.json").exists()
    assert (out_dir / "target_profile_comparison.csv").exists()
    assert (out_dir / "diversity_comparison.csv").exists()
    assert report["ranking_correctness"]["all_checks_passed"] is True
    assert compute_average_pairwise_l1_distance([{"predicted_valence": 0.0, "predicted_arousal": 0.0}]) == 0.0


def test_feedback_integrity_and_append_preservation(tmp_path: Path) -> None:
    cat = _make_synthetic_catalog()
    cat_path = tmp_path / "catalog.csv"
    fb_path = tmp_path / "feedback.jsonl"
    cat.to_csv(cat_path, index=False)

    r1 = record_music_feedback(
        {
            "song_id": 1,
            "liked": True,
            "perceived_mood_before": -0.4,
            "perceived_mood_after": 0.2,
            "session_rating": 5,
            "timestamp": "2026-12-17T02:00:00+00:00",
        },
        feedback_path=fb_path,
        catalog_path=cat_path,
    )
    r2 = record_music_feedback(
        {
            "song_id": 3,
            "liked": False,
            "perceived_mood_before": "anxious",
            "perceived_mood_after": "neutral",
            "session_rating": 2,
        },
        feedback_path=fb_path,
        catalog_path=cat_path,
    )
    loaded = load_music_feedback(fb_path)
    assert len(loaded) == 2
    assert loaded[0] == r1
    assert loaded[1] == r2

    # Invalid cases must all raise ValueError and not corrupt existing file
    invalid_records = [
        {"song_id": 999, "liked": True, "perceived_mood_before": 0.0, "perceived_mood_after": 0.1},
        {"song_id": 1, "liked": "yes", "perceived_mood_before": 0.0, "perceived_mood_after": 0.1},
        {"song_id": 1, "liked": True, "perceived_mood_before": 1.5, "perceived_mood_after": 0.1},
        {"song_id": 1, "liked": True, "perceived_mood_before": "", "perceived_mood_after": 0.1},
        {"song_id": 1, "liked": True, "perceived_mood_before": 0.0, "perceived_mood_after": 0.1, "session_rating": 0},
        {"song_id": 1, "liked": True, "perceived_mood_before": 0.0, "perceived_mood_after": 0.1, "session_rating": 6},
        {"song_id": 1, "liked": True, "perceived_mood_before": 0.0, "perceived_mood_after": 0.1, "timestamp": "not-a-timestamp"},
    ]
    for bad in invalid_records:
        with pytest.raises(ValueError):
            record_music_feedback(bad, feedback_path=fb_path, catalog_path=cat_path)

    assert len(load_music_feedback(fb_path)) == 2
