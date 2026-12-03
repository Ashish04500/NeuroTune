from copy import deepcopy

import pytest

from backend.ml_integration.emotion_adapter import (
    EmotionAdapterError,
    predict_emotional_profile,
    validate_emotional_profile,
)


def test_predict_emotional_profile(assessment_data, emotional_profile):
    result = predict_emotional_profile(assessment_data)
    assert result["status"] == "complete"
    assert result["assessment_method"] == "psychometric_rule_based"
    assert result == emotional_profile


def test_empty_assessment_data_rejected():
    with pytest.raises(EmotionAdapterError):
        predict_emotional_profile({})


def test_missing_questionnaire_version_rejected():
    with pytest.raises(EmotionAdapterError):
        predict_emotional_profile({"responses": {"ANX_01": "Not at all"}})


def test_missing_responses_rejected():
    with pytest.raises(EmotionAdapterError):
        predict_emotional_profile({"questionnaire_version": "v1"})


def test_invalid_question_id_rejected(assessment_data):
    assessment_data["responses"]["Q1"] = "Not at all"
    with pytest.raises(EmotionAdapterError):
        predict_emotional_profile(assessment_data)


def test_invalid_profile_type_rejected():
    with pytest.raises(EmotionAdapterError):
        validate_emotional_profile([])


def test_missing_profile_field_rejected(emotional_profile):
    profile = deepcopy(emotional_profile)
    del profile["context"]
    with pytest.raises(EmotionAdapterError):
        validate_emotional_profile(profile)


def test_missing_emotional_domain_rejected(emotional_profile):
    profile = deepcopy(emotional_profile)
    del profile["emotional_profile"]["anxiety"]
    with pytest.raises(EmotionAdapterError):
        validate_emotional_profile(profile)


def test_invalid_normalized_score_rejected(emotional_profile):
    profile = deepcopy(emotional_profile)
    profile["emotional_profile"]["anxiety"]["normalized_score"] = 101
    with pytest.raises(EmotionAdapterError):
        validate_emotional_profile(profile)


def test_predictor_output_is_validated(assessment_data, emotional_profile):
    result = predict_emotional_profile(
        assessment_data,
        predictor=lambda data: emotional_profile,
    )
    assert result == emotional_profile


def test_invalid_predictor_output_rejected(assessment_data):
    with pytest.raises(EmotionAdapterError):
        predict_emotional_profile(
            assessment_data,
            predictor=lambda data: {"invalid": True},
        )


def test_predictor_exception_wrapped(assessment_data):
    def failing_predictor(data):
        raise RuntimeError("engine failure")

    with pytest.raises(EmotionAdapterError, match="generation failed"):
        predict_emotional_profile(assessment_data, predictor=failing_predictor)
