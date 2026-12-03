from copy import deepcopy

import pytest

from backend.ml_integration.recommendation_adapter import (
    RecommendationAdapterError,
    generate_recommendations,
    validate_recommendation,
    validate_recommendation_result,
)


def test_valid_recommendation_is_accepted(valid_recommendation_result):
    validate_recommendation(valid_recommendation_result["recommendations"][0])


def test_valid_result_is_accepted(valid_recommendation_result):
    validate_recommendation_result(valid_recommendation_result, 5)


def test_missing_recommendation_field_rejected(valid_recommendation_result):
    item = deepcopy(valid_recommendation_result["recommendations"][0])
    del item["duration_minutes"]
    with pytest.raises(RecommendationAdapterError):
        validate_recommendation(item)


def test_invalid_recommendation_score_rejected(valid_recommendation_result):
    item = deepcopy(valid_recommendation_result["recommendations"][0])
    item["ranking_score"] = float("nan")
    with pytest.raises(RecommendationAdapterError):
        validate_recommendation(item)


def test_invalid_recommendation_duration_rejected(valid_recommendation_result):
    item = deepcopy(valid_recommendation_result["recommendations"][0])
    item["duration_minutes"] = 0
    with pytest.raises(RecommendationAdapterError):
        validate_recommendation(item)


def test_invalid_target_domains_rejected(valid_recommendation_result):
    item = deepcopy(valid_recommendation_result["recommendations"][0])
    item["target_domains"] = ["anxiety", ""]
    with pytest.raises(RecommendationAdapterError):
        validate_recommendation(item)


def test_empty_recommendation_list_is_allowed(valid_recommendation_result):
    result = deepcopy(valid_recommendation_result)
    result["recommendations"] = []
    validate_recommendation_result(result, 5)


def test_missing_result_field_rejected(valid_recommendation_result):
    result = deepcopy(valid_recommendation_result)
    del result["limitations"]
    with pytest.raises(RecommendationAdapterError):
        validate_recommendation_result(result, 5)


def test_non_dictionary_result_rejected():
    with pytest.raises(RecommendationAdapterError):
        validate_recommendation_result([], 5)


@pytest.mark.parametrize("top_k", [0, 15, -1, True, 1.5])
def test_invalid_top_k_rejected(
    emotional_profile,
    safety_assessment,
    top_k,
):
    with pytest.raises(RecommendationAdapterError):
        generate_recommendations(
            emotional_profile,
            safety_assessment,
            top_k=top_k,
        )


def test_missing_predictor_uses_real_engine(
    emotional_profile,
    safety_assessment,
    valid_recommendation_result,
):
    result = generate_recommendations(
        emotional_profile,
        safety_assessment,
        emotional_profile["preferences"],
        5,
    )
    assert result == valid_recommendation_result


def test_predictor_receives_all_inputs(
    emotional_profile,
    safety_assessment,
    valid_recommendation_result,
):
    received = {}

    def mock_predictor(profile, safety, preferences, top_k):
        received["profile"] = profile
        received["safety"] = safety
        received["preferences"] = preferences
        received["top_k"] = top_k
        return valid_recommendation_result

    result = generate_recommendations(
        emotional_profile,
        safety_assessment,
        emotional_profile["preferences"],
        5,
        predictor=mock_predictor,
    )
    assert result == valid_recommendation_result
    assert received["profile"] == emotional_profile
    assert received["safety"] == safety_assessment
    assert received["preferences"] == emotional_profile["preferences"]
    assert received["top_k"] == 5


def test_predictor_output_is_validated(
    emotional_profile,
    safety_assessment,
):
    with pytest.raises(RecommendationAdapterError):
        generate_recommendations(
            emotional_profile,
            safety_assessment,
            predictor=lambda *args: {"recommendations": []},
        )


def test_predictor_exception_wrapped(emotional_profile, safety_assessment):
    def failing_predictor(*args):
        raise RuntimeError("recommendation failure")

    with pytest.raises(RecommendationAdapterError, match="prediction failed"):
        generate_recommendations(
            emotional_profile,
            safety_assessment,
            predictor=failing_predictor,
        )


def test_urgent_support_flag_is_passed(
    emotional_profile,
    safety_assessment,
    valid_recommendation_result,
):
    urgent_safety = deepcopy(safety_assessment)
    urgent_safety["support_level"] = "urgent_support"
    urgent_safety["urgent_support_required"] = True
    received = {}

    def mock_predictor(profile, safety, preferences, top_k):
        received["safety"] = safety
        return valid_recommendation_result

    generate_recommendations(
        emotional_profile,
        urgent_safety,
        predictor=mock_predictor,
    )
    assert received["safety"]["urgent_support_required"] is True
