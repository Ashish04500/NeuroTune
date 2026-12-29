"""Synthetic unit tests for Phase 5 Step 4 DEAM music recommendation engine."""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

from ml.music_emotion.catalog import (
    generate_deam_music_catalog,
    load_music_catalog,
)
from ml.music_emotion.feedback import load_music_feedback, record_music_feedback
from ml.music_emotion.recommend import recommend_music
from ml.music_emotion.recommendation_config import MusicRecommendationConfig
from ml.music_emotion.validation import DeamValidationError


def _setup_synthetic_models_and_dataset(
    tmp_path: Path,
) -> tuple[MusicRecommendationConfig, pd.DataFrame]:
    rng = np.random.default_rng(42)
    n_rows = 24
    n_features = 6
    X = rng.normal(0.0, 1.0, size=(n_rows, n_features))
    feat_cols = [f"feat_{i}_mean" for i in range(n_features)]

    df = pd.DataFrame(X, columns=feat_cols)
    df.insert(0, "song_id", np.arange(100, 100 + n_rows, dtype=np.int64))
    y_val = np.clip(0.4 * X[:, 0], -0.8, 0.8)
    y_aro = np.clip(0.4 * X[:, 1], -0.8, 0.8)

    # Deliberately set ground-truth columns to extreme values to verify no leakage
    df["valence_mean"] = 9.0
    df["valence_std"] = 0.1
    df["arousal_mean"] = 1.0
    df["arousal_std"] = 0.1
    df["valence_normalized"] = 1.0
    df["arousal_normalized"] = -1.0

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    et = ExtraTreesRegressor(n_estimators=10, random_state=42).fit(df[feat_cols], y_val)
    rf = RandomForestRegressor(n_estimators=10, random_state=42).fit(df[feat_cols], y_aro)
    joblib.dump(et, models_dir / "valence_best_model.joblib")
    joblib.dump(rf, models_dir / "arousal_best_model.joblib")
    (models_dir / "feature_columns.json").write_text(json.dumps(feat_cols), encoding="utf-8")

    dataset_path = tmp_path / "deam_modeling_dataset.csv"
    df.to_csv(dataset_path, index=False)

    cfg = MusicRecommendationConfig(
        modeling_dataset_path=dataset_path,
        models_dir=models_dir,
        catalog_path=tmp_path / "deam_music_catalog.csv",
        feedback_path=tmp_path / "deam_music_feedback.jsonl",
    )
    return cfg, df


def test_catalog_generation_and_no_ground_truth_leakage(tmp_path: Path) -> None:
    cfg, _ = _setup_synthetic_models_and_dataset(tmp_path)
    cat_df = generate_deam_music_catalog(cfg)

    assert len(cat_df) == 24
    assert list(cat_df.columns) == [
        "song_id",
        "predicted_valence",
        "predicted_arousal",
        "valence_model",
        "arousal_model",
        "catalog_version",
    ]
    # Ground truth was forced to (+1.0, -1.0); predictions must come from saved models
    assert not np.allclose(cat_df["predicted_valence"], 1.0)
    assert not np.allclose(cat_df["predicted_arousal"], -1.0)

    loaded = load_music_catalog(cfg.catalog_path)
    assert len(loaded) == 24

    # Reject catalogue if ground-truth column is present
    bad_cat = cat_df.copy()
    bad_cat["valence_normalized"] = 0.0
    bad_path = tmp_path / "bad_catalog.csv"
    bad_cat.to_csv(bad_path, index=False)
    with pytest.raises(DeamValidationError, match="ground-truth"):
        load_music_catalog(bad_path)


def test_target_range_and_weight_validation() -> None:
    cat = pd.DataFrame(
        {
            "song_id": [1, 2],
            "predicted_valence": [0.0, 0.5],
            "predicted_arousal": [0.0, -0.5],
        }
    )

    with pytest.raises(ValueError, match="target_valence"):
        recommend_music(target_valence=1.5, target_arousal=0.0, top_n=1, catalog_df=cat)

    with pytest.raises(ValueError, match="target_arousal"):
        recommend_music(target_valence=0.0, target_arousal=-1.2, top_n=1, catalog_df=cat)

    with pytest.raises(ValueError, match="sum to 1.0"):
        recommend_music(
            target_valence=0.0,
            target_arousal=0.0,
            valence_weight=0.7,
            arousal_weight=0.7,
            top_n=1,
            catalog_df=cat,
        )

    with pytest.raises(ValueError, match="non-negative"):
        recommend_music(
            target_valence=0.0,
            target_arousal=0.0,
            valence_weight=-0.2,
            arousal_weight=1.2,
            top_n=1,
            catalog_df=cat,
        )


def test_match_shift_deterministic_topn_and_no_duplicates() -> None:
    cat = pd.DataFrame(
        {
            "song_id": [30, 10, 20, 40],
            "predicted_valence": [0.5, 0.5, -0.5, 0.1],
            "predicted_arousal": [0.0, 0.0, -0.5, 0.2],
        }
    )

    # Tie between song_id 10 and 30 must break deterministically by lowest song_id
    match_res = recommend_music(
        target_valence=0.5,
        target_arousal=0.0,
        mode="match",
        top_n=3,
        catalog_df=cat,
    )
    rec_ids = [r["song_id"] for r in match_res["recommendations"]]
    assert rec_ids == [10, 30, 40]
    assert len(rec_ids) == len(set(rec_ids)) == 3
    assert match_res["recommendations"][0]["label"] == "Track #10"
    assert "DEAM" not in match_res["recommendations"][0]["explanation"]
    assert match_res["limitations"]
    assert all("DEAM" not in lim for lim in match_res["limitations"])

    shift_res = recommend_music(
        target_valence=-0.5,
        target_arousal=-0.5,
        current_valence=0.5,
        current_arousal=0.5,
        mode="shift",
        top_n=2,
        catalog_df=cat,
    )
    assert shift_res["mode"] == "shift"
    assert shift_res["recommendations"][0]["song_id"] == 20
    assert "shift from (+0.50, +0.50) toward (-0.50, -0.50)" in shift_res["recommendations"][0]["explanation"]


def test_diversity_behavior() -> None:
    # Two near-identical songs (10, 11) and one slightly farther but distinct song (12)
    cat = pd.DataFrame(
        {
            "song_id": [10, 11, 12],
            "predicted_valence": [0.50, 0.50, 0.40],
            "predicted_arousal": [0.00, 0.01, -0.35],
        }
    )

    no_div = recommend_music(
        target_valence=0.5,
        target_arousal=0.0,
        top_n=2,
        diversity_strength=0.0,
        catalog_df=cat,
    )
    assert [r["song_id"] for r in no_div["recommendations"]] == [10, 11]

    with_div = recommend_music(
        target_valence=0.5,
        target_arousal=0.0,
        top_n=2,
        diversity_strength=0.6,
        catalog_df=cat,
    )
    assert [r["song_id"] for r in with_div["recommendations"]] == [10, 12]


def test_feedback_validation_and_storage(tmp_path: Path) -> None:
    cfg, _ = _setup_synthetic_models_and_dataset(tmp_path)
    generate_deam_music_catalog(cfg)

    saved = record_music_feedback(
        {
            "song_id": 100,
            "liked": True,
            "perceived_mood_before": -0.2,
            "perceived_mood_after": 0.3,
            "session_rating": 4,
        },
        feedback_path=cfg.feedback_path,
        catalog_path=cfg.catalog_path,
    )
    assert saved["song_id"] == 100
    loaded = load_music_feedback(cfg.feedback_path)
    assert len(loaded) == 1
    assert loaded[0]["liked"] is True

    # Invalid song_id must fail
    with pytest.raises(ValueError, match="does not exist"):
        record_music_feedback(
            {
                "song_id": 999999,
                "liked": False,
                "perceived_mood_before": "tense",
                "perceived_mood_after": "calm",
            },
            feedback_path=cfg.feedback_path,
            catalog_path=cfg.catalog_path,
        )

    # Invalid session_rating must fail
    with pytest.raises(ValueError, match="session_rating"):
        record_music_feedback(
            {
                "song_id": 100,
                "liked": True,
                "perceived_mood_before": 0.0,
                "perceived_mood_after": 0.2,
                "session_rating": 6,
            },
            feedback_path=cfg.feedback_path,
            catalog_path=cfg.catalog_path,
        )


def test_shift_mode_direction_aware_and_differs_from_match() -> None:
    """Tests A, B, C: Match preserves baseline; shift favors forward over perpendicular/opposite."""
    # C = (-0.2, 0.0), T = (0.2, 0.0) -> D = (+0.4, 0.0)
    # Track 10: at (0.3, 0.0) -> forward along D, dist=0.05
    # Track 20: at (0.1, 0.1) -> closer/equal Manhattan dist=0.10? Wait:
    #   Track 10: |0.3-0.2|*0.5 + |0-0|*0.5 = 0.05 (target_rel=0.975), dir_cos=+1.0 (dir=1.0)
    #   Track 20: |0.2-0.2|*0.5 + |0.15-0|*0.5 = 0.075? Better: equidistant from T!
    #   Track 20: at (0.2, 0.2) -> dist=0.10 (target_rel=0.95), P=(0.4, 0.2), cos=0.894
    #   Track 30: at (0.0, 0.0) -> dist=0.10 (target_rel=0.95), P=(0.2, 0.0), cos=+1.0
    #   Track 40: at (-0.6, 0.0) -> opposite direction, P=(-0.4, 0.0), cos=-1.0
    #   Track 50: at (0.2, 0.3) -> dist=0.15 (target_rel=0.925), P=(0.4, 0.3), cos=0.8
    #   Track 60: at (0.4, 0.0) -> dist=0.10 (target_rel=0.95), P=(0.6, 0.0), cos=+1.0
    # Compare Track 25 at (0.2, 0.12) [dist=0.06, cos=0.958] vs Track 35 at (0.36, 0.0) [dist=0.08, cos=+1.0]:
    #   Match: Track 25 (dist=0.06) beats Track 35 (dist=0.08)
    #   Shift: Track 25: 0.65*0.97 + 0.35*0.9789 = 0.9731; Track 35: 0.65*0.96 + 0.35*1.0 = 0.9740 -> Track 35 beats Track 25!
    cat = pd.DataFrame(
        {
            "song_id": [25, 35, 40],
            "predicted_valence": [0.20, 0.36, -0.60],
            "predicted_arousal": [0.12, 0.00, 0.00],
        }
    )

    match_res = recommend_music(
        target_valence=0.20,
        target_arousal=0.00,
        current_valence=-0.20,
        current_arousal=0.00,
        mode="match",
        top_n=3,
        catalog_df=cat,
    )
    shift_res = recommend_music(
        target_valence=0.20,
        target_arousal=0.00,
        current_valence=-0.20,
        current_arousal=0.00,
        mode="shift",
        top_n=3,
        catalog_df=cat,
    )

    assert [r["song_id"] for r in match_res["recommendations"]] == [25, 35, 40]
    assert [r["song_id"] for r in shift_res["recommendations"]] == [35, 25, 40]
    assert shift_res["recommendations"][0]["relevance_score"] > shift_res["recommendations"][2]["relevance_score"]


def test_shift_mode_zero_transition_zero_candidate_and_missing_current() -> None:
    """Tests D, E, F: Zero transition, zero candidate vector, and missing current coordinates."""
    cat = pd.DataFrame(
        {
            "song_id": [1, 2, 3],
            "predicted_valence": [-0.2, 0.2, 0.6],
            "predicted_arousal": [0.0, 0.0, 0.0],
        }
    )

    # Test D: current == target -> deterministic target-based fallback
    zero_trans = recommend_music(
        target_valence=0.2,
        target_arousal=0.0,
        current_valence=0.2,
        current_arousal=0.0,
        mode="shift",
        top_n=3,
        catalog_df=cat,
    )
    match_same = recommend_music(
        target_valence=0.2,
        target_arousal=0.0,
        mode="match",
        top_n=3,
        catalog_df=cat,
    )
    assert [r["song_id"] for r in zero_trans["recommendations"]] == [
        r["song_id"] for r in match_same["recommendations"]
    ]
    assert "identical" in zero_trans["recommendations"][0]["explanation"]

    # Test E: track #1 located exactly at current (-0.2, 0.0) -> finite, neutral dir_score=0.5
    zero_cand = recommend_music(
        target_valence=0.2,
        target_arousal=0.0,
        current_valence=-0.2,
        current_arousal=0.0,
        mode="shift",
        top_n=3,
        catalog_df=cat,
    )
    by_id = {r["song_id"]: r for r in zero_cand["recommendations"]}
    assert math.isfinite(by_id[1]["relevance_score"])
    assert 0.0 <= by_id[1]["relevance_score"] <= 1.0
    assert by_id[2]["relevance_score"] == 1.0

    # Test F: missing current coordinates -> backward-compatible fallback + clear explanation
    missing_cur = recommend_music(
        target_valence=0.2,
        target_arousal=0.0,
        mode="shift",
        top_n=3,
        catalog_df=cat,
    )
    assert missing_cur["current_profile"] is None
    assert [r["song_id"] for r in missing_cur["recommendations"]] == [
        r["song_id"] for r in match_same["recommendations"]
    ]
    assert "current coordinates not provided" in missing_cur["recommendations"][0]["explanation"]


def test_shift_mode_boundaries_determinism_diversity_and_contract() -> None:
    """Tests G, H, I, J, K: Boundaries, tie-breaking, MMR diversity, top_n, and contract."""
    cat = pd.DataFrame(
        {
            "song_id": [40, 10, 20, 30],
            "predicted_valence": [-1.0, 1.0, 1.0, -1.0],
            "predicted_arousal": [-1.0, 1.0, 0.99, 1.0],
        }
    )

    for div in (0.0, 0.5, 1.0):
        r1 = recommend_music(
            target_valence=1.0,
            target_arousal=1.0,
            current_valence=-1.0,
            current_arousal=-1.0,
            mode="shift",
            top_n=4,
            diversity_strength=div,
            catalog_df=cat,
        )
        r2 = recommend_music(
            target_valence=1.0,
            target_arousal=1.0,
            current_valence=-1.0,
            current_arousal=-1.0,
            mode="shift",
            top_n=4,
            diversity_strength=div,
            catalog_df=cat,
        )
        assert r1 == r2
        ids = [item["song_id"] for item in r1["recommendations"]]
        assert len(ids) == len(set(ids)) == 4
        for item in r1["recommendations"]:
            assert 0.0 <= item["relevance_score"] <= 1.0
            assert item["label"].startswith("Track #")
            assert "DEAM" not in item["explanation"]

    # Top-N = 1 and invalid top_n > catalog_size
    one = recommend_music(
        target_valence=1.0,
        target_arousal=1.0,
        current_valence=-1.0,
        current_arousal=-1.0,
        mode="shift",
        top_n=1,
        catalog_df=cat,
    )
    assert len(one["recommendations"]) == 1
    with pytest.raises(ValueError, match="exceed catalogue size"):
        recommend_music(
            target_valence=1.0,
            target_arousal=1.0,
            mode="shift",
            top_n=10,
            catalog_df=cat,
        )


def test_match_fixed_expected_outputs_across_weight_configs() -> None:
    """Step 2: Independently calculated expected distances, scores, and ordering for MATCH."""
    # Target: (0.4, -0.2)
    # Track 10: (0.4, 0.2)  -> dv=0.0, da=0.4
    # Track 20: (0.0, -0.2) -> dv=0.4, da=0.0
    # Track 30: (0.2, 0.0)  -> dv=0.2, da=0.2
    # Track 40: (0.2, 0.0)  -> dv=0.2, da=0.2 (ties with 30; 30 < 40)
    cat = pd.DataFrame(
        {
            "song_id": [40, 20, 10, 30],
            "predicted_valence": [0.2, 0.0, 0.4, 0.2],
            "predicted_arousal": [0.0, -0.2, 0.2, 0.0],
        }
    )

    # Default / equal weights (0.5, 0.5): all have d = 0.2 -> r = 0.9; tie-break by song_id
    res_default = recommend_music(target_valence=0.4, target_arousal=-0.2, top_n=4, catalog_df=cat)
    assert [r["song_id"] for r in res_default["recommendations"]] == [10, 20, 30, 40]
    for item in res_default["recommendations"]:
        assert item["emotional_distance"] == 0.2
        assert item["relevance_score"] == 0.9

    # Unequal weights (0.7, 0.3):
    # Track 10: 0.7*0.0 + 0.3*0.4 = 0.12 -> r = 0.94
    # Track 30/40: 0.7*0.2 + 0.3*0.2 = 0.20 -> r = 0.90
    # Track 20: 0.7*0.4 + 0.3*0.0 = 0.28 -> r = 0.86
    res_unequal = recommend_music(
        target_valence=0.4,
        target_arousal=-0.2,
        valence_weight=0.7,
        arousal_weight=0.3,
        top_n=4,
        catalog_df=cat,
    )
    assert [r["song_id"] for r in res_unequal["recommendations"]] == [10, 30, 40, 20]
    assert [r["emotional_distance"] for r in res_unequal["recommendations"]] == [0.12, 0.2, 0.2, 0.28]
    assert [r["relevance_score"] for r in res_unequal["recommendations"]] == [0.94, 0.9, 0.9, 0.86]

    # Valence-only (1.0, 0.0):
    # Track 10: 0.0 (r=1.0), Track 30/40: 0.2 (r=0.9), Track 20: 0.4 (r=0.8)
    res_val = recommend_music(
        target_valence=0.4,
        target_arousal=-0.2,
        valence_weight=1.0,
        arousal_weight=0.0,
        top_n=4,
        catalog_df=cat,
    )
    assert [r["song_id"] for r in res_val["recommendations"]] == [10, 30, 40, 20]
    assert [r["relevance_score"] for r in res_val["recommendations"]] == [1.0, 0.9, 0.9, 0.8]

    # Arousal-only (0.0, 1.0):
    # Track 20: 0.0 (r=1.0), Track 30/40: 0.2 (r=0.9), Track 10: 0.4 (r=0.8)
    res_aro = recommend_music(
        target_valence=0.4,
        target_arousal=-0.2,
        valence_weight=0.0,
        arousal_weight=1.0,
        top_n=4,
        catalog_df=cat,
    )
    assert [r["song_id"] for r in res_aro["recommendations"]] == [20, 30, 40, 10]
    assert [r["relevance_score"] for r in res_aro["recommendations"]] == [1.0, 0.9, 0.9, 0.8]


def test_shift_alignment_edge_cases_and_unequal_weights() -> None:
    """Steps 3 & 5: Forward, opposite, perpendicular, near-zero, partial current, and unequal weights."""
    # C = (0.0, 0.0), T = (0.4, 0.0) -> D = (0.4, 0.0)
    # 1: forward (0.4, 0.0) -> cos=+1.0, dir=1.0, d=0.0, r_target=1.0 -> r_shift=1.0
    # 2: perpendicular (0.0, 0.4) -> cos=0.0, dir=0.5
    # 3: opposite (-0.4, 0.0) -> cos=-1.0, dir=0.0
    # 4: zero candidate at C (0.0, 0.0) -> dir=0.5
    cat = pd.DataFrame(
        {
            "song_id": [1, 2, 3, 4],
            "predicted_valence": [0.4, 0.0, -0.4, 0.0],
            "predicted_arousal": [0.0, 0.4, 0.0, 0.0],
        }
    )
    res = recommend_music(
        target_valence=0.4,
        target_arousal=0.0,
        current_valence=0.0,
        current_arousal=0.0,
        mode="shift",
        top_n=4,
        catalog_df=cat,
    )
    by_id = {r["song_id"]: r for r in res["recommendations"]}
    assert by_id[1]["relevance_score"] == 1.0
    # Track 2: dv=0.4, da=0.4 -> d=0.4, r_target=0.8 -> 0.65*0.8 + 0.35*0.5 = 0.695
    # Track 4: dv=0.4, da=0.0 -> d=0.2, r_target=0.9 -> 0.65*0.9 + 0.35*0.5 = 0.76
    # Track 3: dv=0.8, da=0.0 -> d=0.4, r_target=0.8 -> 0.65*0.8 + 0.35*0.0 = 0.52
    assert by_id[4]["relevance_score"] == 0.76
    assert by_id[2]["relevance_score"] == 0.695
    assert by_id[3]["relevance_score"] == 0.52

    # Near-zero transition vector (norm <= 1e-12) falls back deterministically
    near_zero = recommend_music(
        target_valence=0.4,
        target_arousal=0.0,
        current_valence=0.4 - 5e-13,
        current_arousal=0.0,
        mode="shift",
        top_n=4,
        catalog_df=cat,
    )
    assert all(math.isfinite(r["relevance_score"]) for r in near_zero["recommendations"])
    assert "identical" in near_zero["recommendations"][0]["explanation"]

    # Missing only one current coordinate -> current_profile is None, falls back cleanly
    partial_cur = recommend_music(
        target_valence=0.4,
        target_arousal=0.0,
        current_valence=0.0,
        mode="shift",
        top_n=4,
        catalog_df=cat,
    )
    assert partial_cur["current_profile"] is None
    assert "current coordinates not provided" in partial_cur["recommendations"][0]["explanation"]

    # Unequal weights in shift mode (valence-heavy and arousal-heavy) remain bounded & finite
    for vw, aw in ((0.8, 0.2), (0.2, 0.8)):
        uw = recommend_music(
            target_valence=0.4,
            target_arousal=0.0,
            current_valence=0.0,
            current_arousal=0.0,
            valence_weight=vw,
            arousal_weight=aw,
            mode="shift",
            top_n=4,
            catalog_df=cat,
        )
        for item in uw["recommendations"]:
            assert math.isfinite(item["emotional_distance"])
            assert 0.0 <= item["relevance_score"] <= 1.0

    # Identical track coordinates tie-break deterministically by song_id
    dup_coords = pd.DataFrame(
        {
            "song_id": [30, 10, 20],
            "predicted_valence": [0.2, 0.2, 0.2],
            "predicted_arousal": [0.1, 0.1, 0.1],
        }
    )
    tied = recommend_music(
        target_valence=0.4,
        target_arousal=0.0,
        current_valence=0.0,
        current_arousal=0.0,
        mode="shift",
        top_n=3,
        catalog_df=dup_coords,
    )
    assert [r["song_id"] for r in tied["recommendations"]] == [10, 20, 30]


def test_contract_edge_cases_and_response_schema(tmp_path: Path) -> None:
    """Steps 4, 7, 8: Invalid inputs, empty/single-track catalogues, and exact response schema."""
    empty_cat = pd.DataFrame({"song_id": [], "predicted_valence": [], "predicted_arousal": []})
    with pytest.raises(ValueError, match="exceed catalogue size"):
        recommend_music(target_valence=0.0, target_arousal=0.0, top_n=1, catalog_df=empty_cat)

    single_cat = pd.DataFrame({"song_id": [7], "predicted_valence": [0.1], "predicted_arousal": [-0.1]})
    single_res = recommend_music(target_valence=0.0, target_arousal=0.0, top_n=1, catalog_df=single_cat)
    assert len(single_res["recommendations"]) == 1
    with pytest.raises(ValueError, match="exceed catalogue size"):
        recommend_music(target_valence=0.0, target_arousal=0.0, top_n=2, catalog_df=single_cat)

    # Exact top-level and per-item response keys + JSON serializability
    assert set(single_res.keys()) == {
        "recommendation_engine_version",
        "mode",
        "target_profile",
        "current_profile",
        "weights",
        "diversity_strength",
        "top_n",
        "recommendations",
        "limitations",
    }
    assert set(single_res["recommendations"][0].keys()) == {
        "rank",
        "song_id",
        "label",
        "predicted_valence",
        "predicted_arousal",
        "valence_distance",
        "arousal_distance",
        "emotional_distance",
        "relevance_score",
        "explanation",
    }
    json.dumps(single_res)  # Must serialize cleanly without NumPy scalar objects

    # Invalid current coordinates, NaN, inf, bool, diversity_strength
    for bad_val in (float("nan"), float("inf"), -1.5, 1.5, True):
        with pytest.raises(ValueError):
            recommend_music(
                target_valence=0.0,
                target_arousal=0.0,
                current_valence=bad_val,  # type: ignore[arg-type]
                top_n=1,
                catalog_df=single_cat,
            )
    for bad_div in (-0.1, 1.1, float("nan"), True):
        with pytest.raises(ValueError):
            recommend_music(
                target_valence=0.0,
                target_arousal=0.0,
                diversity_strength=bad_div,  # type: ignore[arg-type]
                top_n=1,
                catalog_df=single_cat,
            )

    # CSV missing required column & duplicate song_id rejected by load_music_catalog
    bad_cols_csv = tmp_path / "missing_col.csv"
    pd.DataFrame({"song_id": [1], "predicted_valence": [0.0]}).to_csv(bad_cols_csv, index=False)
    with pytest.raises(DeamValidationError, match="missing required columns"):
        load_music_catalog(bad_cols_csv)

    dup_csv = tmp_path / "dup_ids.csv"
    pd.DataFrame(
        {"song_id": [1, 1], "predicted_valence": [0.0, 0.1], "predicted_arousal": [0.0, 0.1]}
    ).to_csv(dup_csv, index=False)
    with pytest.raises(DeamValidationError, match="duplicate song_id"):
        load_music_catalog(dup_csv)
