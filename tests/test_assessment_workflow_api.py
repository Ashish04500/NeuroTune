import pytest

from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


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

    assert data["user_id"] == "test_user"
    assert data["emotional_profile"]["status"] == "complete"
    assert data["emotional_profile"]["assessment_method"] == (
        "psychometric_rule_based"
    )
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


def test_complete_assessment_requires_user_id(client, assessment_data):
    response = client.post(
        "/api/assessments/complete",
        json={
            "assessment_data": assessment_data,
        },
    )

    assert response.status_code == 422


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

    assert recommendations["status"] == "urgent_safety_override"
    assert recommendations["routine_activities_suspended"] is True

    urgent_items = recommendations["recommendations"]
    assert len(urgent_items) == 1
    assert urgent_items[0]["recommendation_id"] == "REC_URGENT_01"

    mandatory_guidance = recommendations["mandatory_safety_guidance"]
    assert len(mandatory_guidance) == 1
    assert mandatory_guidance[0]["recommendation_id"] == "REC_URGENT_01"
