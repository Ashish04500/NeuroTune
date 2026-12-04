import pytest

from ml.emotion.cluster_predict import predict_cluster_profile


def test_all_zero_responses_receive_low_reported_pattern(assessment_data):
    result = predict_cluster_profile(assessment_data)

    assert result["status"] == "complete"
    assert result["algorithm"] == "kmeans"
    assert result["cluster_id"] == 1
    assert result["profile_label"] == "Low reported symptom pattern"
    assert result["is_exploratory"] is True
    assert "not a diagnosis" in result["disclaimer"]


def test_missing_required_response_is_not_applicable(assessment_data):
    incomplete = {
        **assessment_data,
        "responses": {
            key: value
            for key, value in assessment_data["responses"].items()
            if key != "ANX_01"
        },
    }

    result = predict_cluster_profile(incomplete)

    assert result["status"] == "not_applicable"
    assert "ANX_01" in result["reason"]


def test_unsupported_questionnaire_version_is_not_applicable(assessment_data):
    unsupported = {
        **assessment_data,
        "questionnaire_version": "v2",
    }

    result = predict_cluster_profile(unsupported)

    assert result["status"] == "not_applicable"
    assert "v1 only" in result["reason"]


def test_empty_responses_are_not_applicable():
    result = predict_cluster_profile({
        "questionnaire_version": "v1",
        "responses": {},
    })

    assert result["status"] == "not_applicable"
