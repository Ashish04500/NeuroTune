
import pytest

from backend.ml_integration.safety_adapter import (
    SafetyAdapterError,
    assess_safety,
    validate_safety_assessment,
)


@pytest.fixture
def emotional_profile():
    return {
        "current_mood": "neutral",
        "symptom_scores": {
            "stress": {"score": 40, "severity": "moderate"},
        },
    }


@pytest.fixture
def safety_responses():
    return {
        "Q1": "example_response",
    }


@pytest.fixture
def valid_safety_assessment():
    return {
        "support_level": "standard",
        "screening_status": "completed",
        "professional_support_recommended": False,
        "urgent_support_required": False,
        "reason_codes": [],
    }


def test_validate_valid_safety_assessment(valid_safety_assessment):
    validate_safety_assessment(valid_safety_assessment)


def test_missing_safety_field_rejected():
    assessment = {
        "support_level": "standard",
        "screening_status": "completed",
        "professional_support_recommended": False,
        "urgent_support_required": False,
    }

    with pytest.raises(SafetyAdapterError):
        validate_safety_assessment(assessment)


def test_invalid_support_level_rejected(valid_safety_assessment):
    valid_safety_assessment["support_level"] = ""

    with pytest.raises(SafetyAdapterError):
        validate_safety_assessment(valid_safety_assessment)


def test_invalid_screening_status_rejected(valid_safety_assessment):
    valid_safety_assessment["screening_status"] = ""

    with pytest.raises(SafetyAdapterError):
        validate_safety_assessment(valid_safety_assessment)


def test_invalid_professional_support_type_rejected(
    valid_safety_assessment,
):
    valid_safety_assessment[
        "professional_support_recommended"
    ] = "yes"

    with pytest.raises(SafetyAdapterError):
        validate_safety_assessment(valid_safety_assessment)


def test_invalid_urgent_support_type_rejected(
    valid_safety_assessment,
):
    valid_safety_assessment["urgent_support_required"] = 1

    with pytest.raises(SafetyAdapterError):
        validate_safety_assessment(valid_safety_assessment)


def test_invalid_reason_codes_rejected(valid_safety_assessment):
    valid_safety_assessment["reason_codes"] = "no_reasons"

    with pytest.raises(SafetyAdapterError):
        validate_safety_assessment(valid_safety_assessment)


def test_empty_reason_code_rejected(valid_safety_assessment):
    valid_safety_assessment["reason_codes"] = [""]

    with pytest.raises(SafetyAdapterError):
        validate_safety_assessment(valid_safety_assessment)


def test_empty_emotional_profile_rejected(safety_responses):
    with pytest.raises(SafetyAdapterError):
        assess_safety({}, safety_responses)


def test_empty_safety_responses_rejected(emotional_profile):
    with pytest.raises(SafetyAdapterError):
        assess_safety(emotional_profile, {})


def test_missing_predictor_rejected(
    emotional_profile,
    safety_responses,
):
    with pytest.raises(
        SafetyAdapterError,
        match="not connected yet",
    ):
        assess_safety(emotional_profile, safety_responses)


def test_assess_safety_with_predictor(
    emotional_profile,
    safety_responses,
    valid_safety_assessment,
):
    def mock_predictor(profile, responses):
        return valid_safety_assessment

    result = assess_safety(
        emotional_profile,
        safety_responses,
        predictor=mock_predictor,
    )

    assert result == valid_safety_assessment


def test_invalid_predictor_output_rejected(
    emotional_profile,
    safety_responses,
):
    def mock_predictor(profile, responses):
        return {"support_level": "standard"}

    with pytest.raises(SafetyAdapterError):
        assess_safety(
            emotional_profile,
            safety_responses,
            predictor=mock_predictor,
        )


def test_predictor_exception_wrapped(
    emotional_profile,
    safety_responses,
):
    def failing_predictor(profile, responses):
        raise RuntimeError("ML model error")

    with pytest.raises(
        SafetyAdapterError,
        match="generation failed",
    ):
        assess_safety(
            emotional_profile,
            safety_responses,
            predictor=failing_predictor,
        )


def test_urgent_support_flag_is_preserved(
    emotional_profile,
    safety_responses,
):
    urgent_result = {
        "support_level": "urgent",
        "screening_status": "completed",
        "professional_support_recommended": True,
        "urgent_support_required": True,
        "reason_codes": ["urgent_support_indicated"],
    }

    def mock_predictor(profile, responses):
        return urgent_result

    result = assess_safety(
        emotional_profile,
        safety_responses,
        predictor=mock_predictor,
    )

    assert result["urgent_support_required"] is True
    assert result["professional_support_recommended"] is True
    assert "urgent_support_indicated" in result["reason_codes"]
