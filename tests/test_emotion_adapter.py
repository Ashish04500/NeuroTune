
import pytest

from backend.ml_integration.emotion_adapter import (
    EmotionAdapterError,
    predict_emotional_profile,
    validate_emotional_profile,
)


@pytest.fixture
def assessment_data():
    return {
        "questionnaire_version": "v1",
        "responses": {"Q1": 2, "Q2": 3},
    }


def test_predict_emotional_profile(assessment_data):
    profile = predict_emotional_profile(assessment_data)

    assert profile["current_mood"] == "neutral"
    assert profile["model_version"] == "mock-v1"

    assert len(profile["symptom_scores"]) == 5

    for domain in profile["symptom_scores"].values():
        assert 0 <= domain["score"] <= 100
        assert domain["severity"]


def test_empty_assessment_rejected():
    with pytest.raises(EmotionAdapterError):
        predict_emotional_profile({})


def test_missing_questionnaire_version_rejected():
    data = {"responses": {"Q1": 2}}

    with pytest.raises(EmotionAdapterError):
        predict_emotional_profile(data)


def test_missing_responses_rejected():
    data = {"questionnaire_version": "v1"}

    with pytest.raises(EmotionAdapterError):
        predict_emotional_profile(data)


def test_score_out_of_range_rejected():
    profile = {
        "symptom_scores": {
            "stress": {"score": 120, "severity": "high"}
        },
        "current_mood": "neutral",
        "questionnaire_version": "v1",
        "model_version": "mock-v1",
        "assessment_method": "mock",
    }

    with pytest.raises(EmotionAdapterError):
        validate_emotional_profile(profile)


def test_missing_emotional_domain_rejected():
    profile = {
        "symptom_scores": {},
        "current_mood": "neutral",
        "questionnaire_version": "v1",
        "model_version": "mock-v1",
        "assessment_method": "mock",
    }

    with pytest.raises(EmotionAdapterError):
        validate_emotional_profile(profile)


def test_invalid_profile_type_rejected():
    with pytest.raises(EmotionAdapterError):
        validate_emotional_profile(None)
