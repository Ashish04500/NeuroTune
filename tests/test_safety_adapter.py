from copy import deepcopy

import pytest

from backend.ml_integration.safety_adapter import (
    SafetyAdapterError,
    assess_safety,
    validate_safety_assessment,
)


def test_validate_valid_safety_assessment(safety_assessment):
    validate_safety_assessment(safety_assessment)


def test_real_safety_engine_returns_valid_result(
    emotional_profile,
    safety_assessment,
):
    result = assess_safety(emotional_profile, None)
    assert result == safety_assessment
    assert result["overall_safety_determined"] is False
    assert result["automatic_contact_notification"] is False


def test_missing_safety_field_rejected(safety_assessment):
    result = deepcopy(safety_assessment)
    del result["safety_policy_version"]
    with pytest.raises(SafetyAdapterError):
        validate_safety_assessment(result)


def test_invalid_support_level_rejected(safety_assessment):
    result = deepcopy(safety_assessment)
    result["support_level"] = "standard"
    with pytest.raises(SafetyAdapterError):
        validate_safety_assessment(result)


def test_invalid_boolean_rejected(safety_assessment):
    result = deepcopy(safety_assessment)
    result["professional_support_recommended"] = "false"
    with pytest.raises(SafetyAdapterError):
        validate_safety_assessment(result)


def test_overall_safety_cannot_be_marked_determined(safety_assessment):
    result = deepcopy(safety_assessment)
    result["overall_safety_determined"] = True
    with pytest.raises(SafetyAdapterError):
        validate_safety_assessment(result)


def test_automatic_notifications_must_remain_disabled(safety_assessment):
    result = deepcopy(safety_assessment)
    result["automatic_contact_notification"] = True
    with pytest.raises(SafetyAdapterError):
        validate_safety_assessment(result)


def test_invalid_reason_codes_rejected(safety_assessment):
    result = deepcopy(safety_assessment)
    result["reason_codes"] = ["   "]
    with pytest.raises(SafetyAdapterError):
        validate_safety_assessment(result)


def test_empty_emotional_profile_rejected():
    with pytest.raises(SafetyAdapterError):
        assess_safety({})


def test_non_dictionary_safety_responses_rejected(emotional_profile):
    with pytest.raises(SafetyAdapterError):
        assess_safety(emotional_profile, [])


def test_empty_safety_responses_are_allowed(emotional_profile):
    result = assess_safety(emotional_profile, {})
    assert result["overall_safety_determined"] is False


def test_missing_predictor_uses_real_engine(
    emotional_profile,
    safety_assessment,
):
    result = assess_safety(emotional_profile)
    assert result == safety_assessment


def test_assess_safety_with_predictor(
    emotional_profile,
    safety_assessment,
):
    calls = []

    def mock_predictor(profile, responses):
        calls.append((profile, responses))
        return safety_assessment

    result = assess_safety(
        emotional_profile,
        None,
        predictor=mock_predictor,
    )
    assert result == safety_assessment
    assert len(calls) == 1
    assert calls[0][0] == emotional_profile


def test_invalid_predictor_output_rejected(emotional_profile):
    with pytest.raises(SafetyAdapterError, match="Missing safety fields"):
        assess_safety(
            emotional_profile,
            predictor=lambda profile, responses: {"support_level": "self_care"},
        )


def test_predictor_exception_wrapped(emotional_profile):
    def failing_predictor(profile, responses):
        raise RuntimeError("safety engine failure")

    with pytest.raises(SafetyAdapterError, match="generation failed"):
        assess_safety(emotional_profile, predictor=failing_predictor)


def test_urgent_support_flag_is_preserved(
    emotional_profile,
    safety_assessment,
):
    urgent_result = deepcopy(safety_assessment)
    urgent_result["support_level"] = "urgent_support"
    urgent_result["urgent_support_required"] = True
    urgent_result["professional_support_recommended"] = True

    result = assess_safety(
        emotional_profile,
        {"immediate_danger_reported": True},
        predictor=lambda profile, responses: urgent_result,
    )
    assert result["urgent_support_required"] is True
    assert result["support_level"] == "urgent_support"
