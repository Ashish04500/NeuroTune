"""Unit tests for NeuroTune Phase 2 emotional profiling engine."""

from __future__ import annotations

import json

import pytest

from ml.emotion import (
    ASSESSMENT_METHOD,
    PROFILE_VERSION,
    predict_emotional_profile,
)

SCORE_TO_OPTION = {
    0: "Not at all",
    1: "Several days",
    2: "More than half the days",
    3: "Nearly every day",
}


def _make_item_responses(prefix: str, item_scores: list[int]) -> dict[str, str]:
    return {
        f"{prefix}_{idx:02d}": SCORE_TO_OPTION[score]
        for idx, score in enumerate(item_scores, start=1)
    }


def _base_context_and_prefs() -> dict[str, object]:
    return {
        "CTX_01": "Calm",
        "CTX_02": ["Academic workload"],
        "CTX_03": "Slightly",
        "CTX_04": "Well supported",
        "PREF_01": ["Music", "Breathing exercises"],
        "PREF_02": ["Lo-fi", "Instrumental"],
        "PREF_03": "15",
    }


def _build_complete_payload(
    gad7_scores: list[int],
    phq9_scores: list[int],
    overrides: dict[str, object] | None = None,
) -> dict[str, object]:
    responses: dict[str, object] = {
        **_make_item_responses("ANX", gad7_scores),
        **_make_item_responses("DEP", phq9_scores),
        **_base_context_and_prefs(),
    }
    if overrides:
        responses.update(overrides)
    return {
        "questionnaire_version": "v1",
        "responses": responses,
    }


def test_complete_minimum_scores_and_json_serialization() -> None:
    payload = _build_complete_payload([0] * 7, [0] * 9)
    profile = predict_emotional_profile(payload)

    assert profile["status"] == "complete"
    assert profile["questionnaire_version"] == "v1"
    assert profile["profile_version"] == PROFILE_VERSION
    assert profile["assessment_method"] == ASSESSMENT_METHOD

    anx = profile["emotional_profile"]["anxiety"]
    assert anx == {
        "instrument": "GAD-7",
        "assessment_status": "complete",
        "raw_score": 0,
        "maximum_score": 21,
        "normalized_score": 0.0,
        "severity_band": "Minimal anxiety",
    }

    dep = profile["emotional_profile"]["depressive_symptoms"]
    assert dep == {
        "instrument": "PHQ-9",
        "assessment_status": "complete",
        "raw_score": 0,
        "maximum_score": 27,
        "normalized_score": 0.0,
        "severity_band": "Minimal depression",
    }

    assert profile["safety_flags"]["dep_09_status"] == "negative"
    assert profile["safety_flags"]["requires_safety_follow_up"] is False
    assert profile["safety_flags"]["overall_safety_determined"] is False
    assert profile["safety_flags"]["automated_emergency_notifications"] is False
    assert any("rule-based psychometric prototype" in item for item in profile["limitations"])

    serialized = json.dumps(profile)
    assert isinstance(serialized, str)


def test_mild_moderate_and_high_symptom_profiles() -> None:
    mild = predict_emotional_profile(
        _build_complete_payload([1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0, 0])
    )
    assert mild["emotional_profile"]["anxiety"]["raw_score"] == 5
    assert mild["emotional_profile"]["anxiety"]["severity_band"] == "Mild anxiety"
    assert mild["emotional_profile"]["depressive_symptoms"]["raw_score"] == 6
    assert mild["emotional_profile"]["depressive_symptoms"]["severity_band"] == "Mild depression"

    moderate = predict_emotional_profile(
        _build_complete_payload([2, 2, 2, 2, 2, 0, 0], [2, 2, 2, 2, 2, 2, 0, 0, 0])
    )
    assert moderate["emotional_profile"]["anxiety"]["raw_score"] == 10
    assert moderate["emotional_profile"]["anxiety"]["severity_band"] == "Moderate anxiety"
    assert moderate["emotional_profile"]["depressive_symptoms"]["raw_score"] == 12
    assert moderate["emotional_profile"]["depressive_symptoms"]["severity_band"] == "Moderate depression"

    high = predict_emotional_profile(
        _build_complete_payload([3, 3, 3, 3, 3, 3, 3], [3, 3, 3, 3, 3, 3, 3, 3, 0])
    )
    assert high["emotional_profile"]["anxiety"]["raw_score"] == 21
    assert high["emotional_profile"]["anxiety"]["normalized_score"] == 100.0
    assert high["emotional_profile"]["anxiety"]["severity_band"] == "Severe anxiety"
    assert high["emotional_profile"]["depressive_symptoms"]["raw_score"] == 24
    assert high["emotional_profile"]["depressive_symptoms"]["severity_band"] == "Severe depression"


@pytest.mark.parametrize(
    ("scores", "expected_total", "expected_band"),
    [
        ([0, 0, 0, 0, 0, 0, 0], 0, "Minimal anxiety"),
        ([1, 1, 1, 1, 0, 0, 0], 4, "Minimal anxiety"),
        ([1, 1, 1, 1, 1, 0, 0], 5, "Mild anxiety"),
        ([2, 2, 2, 1, 1, 1, 0], 9, "Mild anxiety"),
        ([2, 2, 2, 2, 2, 0, 0], 10, "Moderate anxiety"),
        ([2, 2, 2, 2, 2, 2, 2], 14, "Moderate anxiety"),
        ([3, 3, 3, 3, 3, 0, 0], 15, "Severe anxiety"),
        ([3, 3, 3, 3, 3, 3, 3], 21, "Severe anxiety"),
    ],
)
def test_gad7_severity_boundaries(
    scores: list[int],
    expected_total: int,
    expected_band: str,
) -> None:
    profile = predict_emotional_profile(_build_complete_payload(scores, [0] * 9))
    anx = profile["emotional_profile"]["anxiety"]
    assert anx["raw_score"] == expected_total
    assert anx["severity_band"] == expected_band


@pytest.mark.parametrize(
    ("scores", "expected_total", "expected_band"),
    [
        ([0, 0, 0, 0, 0, 0, 0, 0, 0], 0, "Minimal depression"),
        ([1, 1, 1, 1, 0, 0, 0, 0, 0], 4, "Minimal depression"),
        ([1, 1, 1, 1, 1, 0, 0, 0, 0], 5, "Mild depression"),
        ([1, 1, 1, 1, 1, 1, 1, 2, 0], 9, "Mild depression"),
        ([2, 2, 2, 2, 2, 0, 0, 0, 0], 10, "Moderate depression"),
        ([2, 2, 2, 2, 2, 2, 2, 0, 0], 14, "Moderate depression"),
        ([2, 2, 2, 2, 2, 2, 2, 1, 0], 15, "Moderately severe depression"),
        ([3, 3, 3, 3, 3, 2, 2, 0, 0], 19, "Moderately severe depression"),
        ([3, 3, 3, 3, 3, 3, 2, 0, 0], 20, "Severe depression"),
        ([3, 3, 3, 3, 3, 3, 3, 3, 3], 27, "Severe depression"),
    ],
)
def test_phq9_severity_boundaries(
    scores: list[int],
    expected_total: int,
    expected_band: str,
) -> None:
    profile = predict_emotional_profile(_build_complete_payload([0] * 7, scores))
    dep = profile["emotional_profile"]["depressive_symptoms"]
    assert dep["raw_score"] == expected_total
    assert dep["severity_band"] == expected_band


def test_positive_dep09_with_low_aggregate_scores() -> None:
    payload = _build_complete_payload([0] * 7, [0, 0, 0, 0, 0, 0, 0, 0, 1])
    profile = predict_emotional_profile(payload)

    dep = profile["emotional_profile"]["depressive_symptoms"]
    assert dep["raw_score"] == 1
    assert dep["severity_band"] == "Minimal depression"

    assert profile["safety_flags"]["dep_09_status"] == "positive"
    assert profile["safety_flags"]["requires_safety_follow_up"] is True
    assert profile["safety_flags"]["overall_safety_determined"] is False


def test_incomplete_phq9_does_not_suppress_positive_dep09() -> None:
    payload = {
        "questionnaire_version": "v1",
        "responses": {
            "DEP_01": "Not at all",
            "DEP_09": "Several days",
        },
    }
    profile = predict_emotional_profile(payload)

    assert profile["status"] == "partial"
    dep = profile["emotional_profile"]["depressive_symptoms"]
    assert dep["assessment_status"] == "incomplete"
    assert dep["raw_score"] is None
    assert dep["normalized_score"] is None
    assert dep["severity_band"] is None

    assert profile["safety_flags"]["dep_09_status"] == "positive"
    assert profile["safety_flags"]["requires_safety_follow_up"] is True
    assert profile["safety_flags"]["overall_safety_determined"] is False


def test_missing_and_declined_responses_completeness() -> None:
    empty_profile = predict_emotional_profile(
        {"questionnaire_version": "v1", "responses": {}}
    )
    assert empty_profile["status"] == "empty"
    assert empty_profile["assessment_completeness"]["active_items_answered"] == 0
    assert empty_profile["assessment_completeness"]["active_items_total"] == 23
    assert empty_profile["safety_flags"]["dep_09_status"] == "undetermined"
    assert empty_profile["safety_flags"]["requires_safety_follow_up"] is None

    declined_payload = _build_complete_payload(
        [0] * 7,
        [0] * 9,
        overrides={
            "CTX_01": "Prefer not to answer",
            "CTX_02": ["Prefer not to answer"],
        },
    )
    declined_profile = predict_emotional_profile(declined_payload)
    assert declined_profile["status"] == "complete"
    comp = declined_profile["assessment_completeness"]
    assert comp["active_items_answered"] == 23
    assert comp["active_items_declined"] == 2
    assert comp["active_items_substantive"] == 21
    assert comp["declined_question_ids"] == ["CTX_01", "CTX_02"]


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError, match="dictionary"):
        predict_emotional_profile(["invalid"])  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Unsupported questionnaire_version"):
        predict_emotional_profile({"questionnaire_version": "v2", "responses": {}})

    with pytest.raises(ValueError, match="Unknown question_id"):
        predict_emotional_profile(
            {"questionnaire_version": "v1", "responses": {"BAD_01": "Yes"}}
        )

    with pytest.raises(ValueError, match="Invalid response"):
        predict_emotional_profile(
            {"questionnaire_version": "v1", "responses": {"ANX_01": "Always"}}
        )

    with pytest.raises(ValueError, match="Mutually exclusive"):
        predict_emotional_profile(
            {
                "questionnaire_version": "v1",
                "responses": {"PREF_01": ["Music", "No preference"]},
            }
        )


def test_disabled_instruments_unavailable_and_reject_responses() -> None:
    profile = predict_emotional_profile(_build_complete_payload([0] * 7, [0] * 9))
    for domain_key, instrument in (
        ("stress", "PSS-10"),
        ("fatigue", "PROMIS Fatigue 4a"),
        ("sleep_disturbance", "PROMIS Sleep Disturbance 4a"),
    ):
        entry = profile["emotional_profile"][domain_key]
        assert entry == {
            "instrument": instrument,
            "assessment_status": "unavailable",
            "raw_score": None,
            "maximum_score": None,
            "normalized_score": None,
            "severity_band": None,
        }

    for disabled_qid in ("STR_01", "FAT_01", "SLP_01", "SAF_01"):
        with pytest.raises(ValueError, match="disabled"):
            predict_emotional_profile(
                {
                    "questionnaire_version": "v1",
                    "responses": {disabled_qid: "Not at all"},
                }
            )


def test_context_and_preferences_extracted_with_exact_types() -> None:
    payload = _build_complete_payload(
        [0] * 7,
        [0] * 9,
        overrides={
            "CTX_01": "Overwhelmed",
            "PREF_03": "30+ minutes",
        },
    )
    profile = predict_emotional_profile(payload)

    assert profile["context"] == {
        "current_mood": "Overwhelmed",
        "stress_sources": ["Academic workload"],
        "academic_functioning": "Slightly",
        "perceived_social_support": "Well supported",
    }
    assert profile["preferences"] == {
        "relaxation_activities": ["Music", "Breathing exercises"],
        "music_preferences": ["Lo-fi", "Instrumental"],
        "preferred_duration_minutes": "30+ minutes",
    }
    assert isinstance(profile["preferences"]["preferred_duration_minutes"], str)
    # Single contextual mood "Overwhelmed" does not alter clinical scores
    assert profile["emotional_profile"]["anxiety"]["raw_score"] == 0
    assert profile["emotional_profile"]["depressive_symptoms"]["raw_score"] == 0
