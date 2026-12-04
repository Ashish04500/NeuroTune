import pytest

from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture
def client(isolated_test_client):
    return isolated_test_client



def test_complete_assessment_success(client, assessment_data):
    response = client.post(
        "/api/assessments/complete",
        json={
            "user_id": "test_user",
            "assessment_data": assessment_data,
            "top_k": 5,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["user_id"] == "1"
    assert data["emotional_profile"]["status"] == "complete"
    assert data["emotional_profile"]["assessment_method"] == (
        "psychometric_rule_based"
    )
    ml_profile = data["emotional_profile"]["ml_cluster_profile"]
    assert ml_profile["status"] == "complete"
    assert ml_profile["cluster_id"] == 1
    assert ml_profile["is_exploratory"] is True
    assert "not a diagnosis" in ml_profile["disclaimer"].lower()
    assert data["safety_assessment"]["overall_safety_determined"] is False
    assert data["safety_assessment"]["automatic_contact_notification"] is False
    assert data["recommendation_result"]["status"] == "ok"
    assert len(data["recommendation_result"]["recommendations"]) <= 5


def test_complete_assessment_rejects_invalid_questionnaire(
    client,
    assessment_data,
):
    invalid_data = {
        **assessment_data,
        "responses": {
            **assessment_data["responses"],
            "Q1": "invalid",
        },
    }

    response = client.post(
        "/api/assessments/complete",
        json={
            "user_id": "test_user",
            "assessment_data": invalid_data,
        },
    )

    assert response.status_code == 400
    assert "Unknown question_id" in response.json()["detail"]


def test_complete_assessment_rejects_invalid_top_k(
    client,
    assessment_data,
):
    response = client.post(
        "/api/assessments/complete",
        json={
            "user_id": "test_user",
            "assessment_data": assessment_data,
            "top_k": 0,
        },
    )

    assert response.status_code == 422


def test_complete_assessment_uses_authenticated_student_id(
    client,
    assessment_data,
):
    response = client.post(
        "/api/assessments/complete",
        json={
            "assessment_data": assessment_data,
        },
    )

    assert response.status_code == 200
    assert response.json()["user_id"] == "1"


def test_complete_assessment_urgent_support_suspends_routine_recommendations(
    client,
    assessment_data,
):
    response = client.post(
        "/api/assessments/complete",
        json={
            "user_id": "test_user",
            "assessment_data": assessment_data,
            "safety_responses": {
                "immediate_danger_reported": True,
            },
        },
    )

    assert response.status_code == 200

    data = response.json()
    safety = data["safety_assessment"]
    recommendations = data["recommendation_result"]

    assert safety["support_level"] == "urgent_support"
    assert safety["urgent_support_required"] is True
    assert safety["overall_safety_determined"] is False
    assert data["emotional_profile"]["ml_cluster_profile"]["status"] == "complete"

    assert recommendations["status"] == "urgent_safety_override"
    assert recommendations["routine_activities_suspended"] is True

    urgent_items = recommendations["recommendations"]
    assert len(urgent_items) == 1
    assert urgent_items[0]["recommendation_id"] == "REC_URGENT_01"

    mandatory_guidance = recommendations["mandatory_safety_guidance"]
    assert len(mandatory_guidance) == 1
    assert mandatory_guidance[0]["recommendation_id"] == "REC_URGENT_01"
@pytest.mark.parametrize("top_k", [True, "5", 0, 15, 1.5])
def test_complete_assessment_rejects_invalid_top_k_types_and_ranges(
    client,
    assessment_data,
    top_k,
):
    response = client.post(
        "/api/assessments/complete",
        json={
            "assessment_data": assessment_data,
            "top_k": top_k,
        },
    )

    assert response.status_code == 422


def test_empty_questionnaire_is_accepted_as_undetermined(
    client,
):
    response = client.post(
        "/api/assessments/complete",
        json={
            "assessment_data": {
                "questionnaire_version": "v1",
                "responses": {},
            },
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["emotional_profile"]["status"] == "empty"
    assert data["emotional_profile"]["assessment_completeness"][
        "active_items_answered"
    ] == 0

    safety = data["safety_assessment"]
    assert data["emotional_profile"]["ml_cluster_profile"]["status"] == "not_applicable"
    assert safety["support_level"] == "undetermined"
    assert safety["overall_safety_determined"] is False
    assert safety["automatic_contact_notification"] is False


def test_positive_phq9_item9_requires_professional_follow_up(
    client,
    assessment_data,
):
    positive_data = {
        **assessment_data,
        "responses": {
            **assessment_data["responses"],
            "DEP_09": "Several days",
        },
    }

    response = client.post(
        "/api/assessments/complete",
        json={
            "assessment_data": positive_data,
        },
    )

    assert response.status_code == 200

    data = response.json()
    safety = data["safety_assessment"]

    assert data["emotional_profile"]["ml_cluster_profile"]["status"] == "complete"
    assert safety["support_level"] == "professional_support"
    assert safety["requires_safety_follow_up"] is True
    assert safety["professional_support_recommended"] is True
    assert safety["overall_safety_determined"] is False
    assert safety["automatic_contact_notification"] is False
    assert "PHQ9_ITEM9_POSITIVE" in safety["reason_codes"]
