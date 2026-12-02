
import pytest

from backend.services.recommendation_service import (
    RecommendationServiceError,
    generate_music_recommendations,
)


@pytest.fixture
def emotional_profile():
    return {
        "current_mood": "neutral",
        "symptom_scores": {},
    }


@pytest.fixture
def safety_assessment():
    return {
        "support_level": "example",
        "screening_status": "example",
        "professional_support_recommended": False,
        "urgent_support_required": False,
        "reason_codes": [],
    }


@pytest.fixture
def valid_result():
    return {
        "recommendations": [
            {
                "recommendation_id": "REC-001",
                "category": "music",
                "title": "Relaxing instrumental music",
                "ranking_score": 0.87,
                "duration": 10,
                "target_domains": ["stress"],
                "resource_id": "RESOURCE-001",
                "reason": "Example test recommendation.",
            }
        ]
    }


def test_generate_recommendations_success(
    emotional_profile,
    safety_assessment,
    valid_result,
):
    def fake_predictor(*args):
        return valid_result

    result = generate_music_recommendations(
        emotional_profile,
        safety_assessment,
        predictor=fake_predictor,
    )

    assert result == valid_result


def test_missing_predictor_is_rejected(
    emotional_profile,
    safety_assessment,
):
    with pytest.raises(
        RecommendationServiceError,
        match="not connected",
    ):
        generate_music_recommendations(
            emotional_profile,
            safety_assessment,
        )


def test_invalid_predictor_output_is_rejected(
    emotional_profile,
    safety_assessment,
):
    def fake_predictor(*args):
        return {"invalid": []}

    with pytest.raises(RecommendationServiceError):
        generate_music_recommendations(
            emotional_profile,
            safety_assessment,
            predictor=fake_predictor,
        )


def test_predictor_exception_is_wrapped(
    emotional_profile,
    safety_assessment,
):
    def fake_predictor(*args):
        raise RuntimeError("ML model unavailable")

    with pytest.raises(
        RecommendationServiceError,
        match="ML model unavailable",
    ):
        generate_music_recommendations(
            emotional_profile,
            safety_assessment,
            predictor=fake_predictor,
        )


def test_invalid_top_k_is_rejected(
    emotional_profile,
    safety_assessment,
):
    with pytest.raises(RecommendationServiceError):
        generate_music_recommendations(
            emotional_profile,
            safety_assessment,
            top_k=0,
            predictor=lambda *args: {"recommendations": []},
        )
