import pytest

from backend.services.recommendation_service import (
    RecommendationServiceError,
    generate_music_recommendations,
)


def test_generate_recommendations_success(
    emotional_profile,
    safety_assessment,
    valid_recommendation_result,
):
    result = generate_music_recommendations(
        emotional_profile,
        safety_assessment,
        emotional_profile["preferences"],
    )
    assert result == valid_recommendation_result


def test_missing_predictor_uses_real_engine(
    emotional_profile,
    safety_assessment,
):
    result = generate_music_recommendations(
        emotional_profile,
        safety_assessment,
    )
    assert "recommendations" in result
    assert len(result["recommendations"]) <= 5


def test_service_passes_predictor(
    emotional_profile,
    safety_assessment,
    valid_recommendation_result,
):
    result = generate_music_recommendations(
        emotional_profile,
        safety_assessment,
        predictor=lambda *args: valid_recommendation_result,
    )
    assert result == valid_recommendation_result


def test_service_wraps_adapter_error(emotional_profile, safety_assessment):
    def failing_predictor(*args):
        raise RuntimeError("engine failure")

    with pytest.raises(RecommendationServiceError):
        generate_music_recommendations(
            emotional_profile,
            safety_assessment,
            predictor=failing_predictor,
        )


def test_invalid_input_is_rejected():
    with pytest.raises(RecommendationServiceError):
        generate_music_recommendations({}, {})
