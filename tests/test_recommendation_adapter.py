
import pytest

from backend.ml_integration.recommendation_adapter import (
    RecommendationAdapterError,
    generate_recommendations,
    validate_recommendation,
    validate_recommendation_result,
)


@pytest.fixture
def valid_recommendation():
    return {
        "recommendation_id": "REC-001",
        "category": "music",
        "title": "Relaxing instrumental music",
        "ranking_score": 0.87,
        "duration": 10,
        "target_domains": ["stress", "anxiety"],
        "resource_id": "RESOURCE-001",
        "reason": "Selected based on the supplied emotional profile.",
    }


@pytest.fixture
def valid_result(valid_recommendation):
    return {"recommendations": [valid_recommendation]}


@pytest.fixture
def emotional_profile():
    return {"current_mood": "neutral"}


@pytest.fixture
def safety_assessment():
    return {
        "support_level": "example",
        "screening_status": "example",
        "professional_support_recommended": False,
        "urgent_support_required": False,
        "reason_codes": [],
    }


def test_valid_recommendation_is_accepted(valid_recommendation):
    validate_recommendation(valid_recommendation)


def test_missing_recommendation_field_is_rejected(valid_recommendation):
    del valid_recommendation["title"]

    with pytest.raises(RecommendationAdapterError):
        validate_recommendation(valid_recommendation)


@pytest.mark.parametrize(
    "field",
    ["recommendation_id", "category", "title", "resource_id", "reason"],
)
def test_empty_string_field_is_rejected(valid_recommendation, field):
    valid_recommendation[field] = " "

    with pytest.raises(RecommendationAdapterError):
        validate_recommendation(valid_recommendation)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -float("inf"), True, "0.8"])
def test_invalid_ranking_score_is_rejected(valid_recommendation, score):
    valid_recommendation["ranking_score"] = score

    with pytest.raises(RecommendationAdapterError):
        validate_recommendation(valid_recommendation)


@pytest.mark.parametrize("duration", [0, -1, float("inf"), float("nan"), True, " "])
def test_invalid_duration_is_rejected(valid_recommendation, duration):
    valid_recommendation["duration"] = duration

    with pytest.raises(RecommendationAdapterError):
        validate_recommendation(valid_recommendation)


@pytest.mark.parametrize(
    "domains",
    [[], "stress", [""], ["anxiety", " "]],
)
def test_invalid_target_domains_are_rejected(valid_recommendation, domains):
    valid_recommendation["target_domains"] = domains

    with pytest.raises(RecommendationAdapterError):
        validate_recommendation(valid_recommendation)


def test_non_dictionary_recommendation_is_rejected():
    with pytest.raises(RecommendationAdapterError):
        validate_recommendation("not a dictionary")


def test_valid_result_is_accepted(valid_result):
    validate_recommendation_result(valid_result, top_k=5)


def test_missing_recommendations_key_is_rejected():
    with pytest.raises(RecommendationAdapterError):
        validate_recommendation_result({}, top_k=5)


def test_recommendations_must_be_a_list():
    with pytest.raises(RecommendationAdapterError):
        validate_recommendation_result(
            {"recommendations": "not a list"},
            top_k=5,
        )


def test_more_than_top_k_recommendations_are_rejected(valid_recommendation):
    result = {
        "recommendations": [
            valid_recommendation,
            valid_recommendation,
        ]
    }

    with pytest.raises(RecommendationAdapterError):
        validate_recommendation_result(result, top_k=1)


def test_empty_recommendation_list_is_allowed():
    validate_recommendation_result({"recommendations": []}, top_k=5)


def test_empty_emotional_profile_is_rejected(safety_assessment):
    with pytest.raises(RecommendationAdapterError):
        generate_recommendations(
            {},
            safety_assessment,
            predictor=lambda *args: {},
        )


def test_empty_safety_assessment_is_rejected(emotional_profile):
    with pytest.raises(RecommendationAdapterError):
        generate_recommendations(
            emotional_profile,
            {},
            predictor=lambda *args: {},
        )


def test_invalid_preferences_are_rejected(emotional_profile, safety_assessment):
    with pytest.raises(RecommendationAdapterError):
        generate_recommendations(
            emotional_profile,
            safety_assessment,
            preferences="invalid",
            predictor=lambda *args: {},
        )


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True, "5"])
def test_invalid_top_k_is_rejected(
    emotional_profile,
    safety_assessment,
    top_k,
):
    with pytest.raises(RecommendationAdapterError):
        generate_recommendations(
            emotional_profile,
            safety_assessment,
            top_k=top_k,
            predictor=lambda *args: {},
        )


def test_missing_predictor_is_rejected(emotional_profile, safety_assessment):
    with pytest.raises(
        RecommendationAdapterError,
        match="not connected",
    ):
        generate_recommendations(
            emotional_profile,
            safety_assessment,
        )


def test_predictor_receives_all_inputs(
    emotional_profile,
    safety_assessment,
    valid_result,
):
    preferences = {"genre": "instrumental"}
    received = {}

    def fake_predictor(profile, safety, prefs, top_k):
        received["profile"] = profile
        received["safety"] = safety
        received["preferences"] = prefs
        received["top_k"] = top_k
        return valid_result

    result = generate_recommendations(
        emotional_profile,
        safety_assessment,
        preferences=preferences,
        top_k=5,
        predictor=fake_predictor,
    )

    assert result == valid_result
    assert received["profile"] == emotional_profile
    assert received["safety"] == safety_assessment
    assert received["preferences"] == preferences
    assert received["top_k"] == 5


def test_invalid_predictor_output_is_rejected(
    emotional_profile,
    safety_assessment,
):
    with pytest.raises(RecommendationAdapterError):
        generate_recommendations(
            emotional_profile,
            safety_assessment,
            predictor=lambda *args: {"wrong_key": []},
        )


def test_predictor_exception_is_wrapped(
    emotional_profile,
    safety_assessment,
):
    def failing_predictor(*args):
        raise RuntimeError("Model unavailable")

    with pytest.raises(
        RecommendationAdapterError,
        match="Model unavailable",
    ):
        generate_recommendations(
            emotional_profile,
            safety_assessment,
            predictor=failing_predictor,
        )


def test_urgent_support_flag_is_passed_to_predictor(
    emotional_profile,
    safety_assessment,
):
    safety_assessment["urgent_support_required"] = True
    received = {}

    def fake_predictor(profile, safety, preferences, top_k):
        received["urgent_support_required"] = safety[
            "urgent_support_required"
        ]
        return {"recommendations": []}

    generate_recommendations(
        emotional_profile,
        safety_assessment,
        predictor=fake_predictor,
    )

    assert received["urgent_support_required"] is True
