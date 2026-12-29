"""Focused unit tests for the synthetic recommendation evaluation module."""

from __future__ import annotations

import math

import pytest

from ml.music_emotion.evaluate_recommendation import (
    compare_rankings,
    compute_emotional_diversity,
    compute_mean_directional_alignment,
    compute_mean_target_distance,
    compute_mean_target_proximity,
    run_evaluation,
)


def test_descriptive_metrics_on_known_coordinates() -> None:
    recs = [
        {"song_id": 1, "predicted_valence": 0.5, "predicted_arousal": 0.0, "emotional_distance": 0.2},
        {"song_id": 2, "predicted_valence": -0.5, "predicted_arousal": 0.0, "emotional_distance": 0.6},
    ]
    assert compute_mean_target_distance(recs) == pytest.approx(0.4)
    assert compute_mean_target_proximity(recs) == pytest.approx(0.8)  # (0.9 + 0.7) / 2

    # Transition (0,0) -> (1,0): track 1 cos=+1 (1.0), track 2 cos=-1 (0.0) -> mean 0.5
    align = compute_mean_directional_alignment(
        recs, current_v=0.0, current_a=0.0, target_v=1.0, target_a=0.0
    )
    assert align == pytest.approx(0.5)

    # Zero transition returns None (N/A)
    assert (
        compute_mean_directional_alignment(
            recs, current_v=0.2, current_a=0.3, target_v=0.2, target_a=0.3
        )
        is None
    )

    # Diversity is bounded in [0, 1] and None when < 2 tracks
    div = compute_emotional_diversity(recs)
    assert div is not None and 0.0 <= div <= 1.0
    assert div == pytest.approx(1.0 / (2.0 * math.sqrt(2.0)))
    assert compute_emotional_diversity(recs[:1]) is None


def test_ranking_comparison_and_evaluation_determinism() -> None:
    cmp_res = compare_rankings(
        [{"song_id": 10}, {"song_id": 20}, {"song_id": 30}],
        [{"song_id": 20}, {"song_id": 10}, {"song_id": 40}],
    )
    assert cmp_res["diff_positions"] == 3
    assert cmp_res["top1_changed"] is True
    assert cmp_res["top_k_overlap"] == 2

    r1 = run_evaluation(top_n=5)
    r2 = run_evaluation(top_n=5)
    assert r1 == r2
    assert r1["determinism_ok"] is True
    assert r1["uniqueness_ok"] is True
