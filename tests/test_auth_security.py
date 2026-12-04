import pytest


@pytest.fixture
def client(isolated_test_client):
    return isolated_test_client


def register_second_student(client):
    response = client.post(
        "/api/auth/register",
        json={
            "full_name": "Second Student",
            "email": "second.student@neurotune.test",
            "password": "SecondPassword123!",
            "college_name": "Test College",
            "department": "Computer Science",
            "course": "B.Tech",
            "academic_year": "2nd Year",
        },
    )
    assert response.status_code == 201, response.text
    return response.json()


def create_first_student_assessment(client):
    response = client.post(
        "/api/assessments",
        json={
            "user_id": "spoofed-user",
            "reported_mood": "stressed",
            "mood_intensity": 7,
            "emotional_goal": "relaxation",
        },
    )
    assert response.status_code == 201, response.text
    assert response.json()["user_id"] == "1"
    return response.json()["id"]


def test_protected_endpoints_reject_missing_token(client, assessment_data):
    client.headers.pop("Authorization", None)

    requests = [
        ("GET", "/api/auth/me", None),
        ("POST", "/api/assessments", {
            "reported_mood": "calm", "mood_intensity": 4,
        }),
        ("POST", "/api/assessments/complete", {
            "assessment_data": assessment_data,
        }),
        ("GET", "/api/assessments/1", None),
        ("GET", "/api/users/1/assessments", None),
        ("POST", "/api/sessions", {
            "assessment_id": 1, "track_name": "Test Track",
        }),
        ("GET", "/api/sessions/1", None),
        ("PATCH", "/api/sessions/1/end", None),
        ("POST", "/api/feedback", {"session_id": 1, "rating": 4}),
        ("GET", "/api/sessions/1/feedback", None),
    ]

    for method, path, payload in requests:
        response = client.request(method, path, json=payload)
        assert response.status_code == 401, (
            f"{method} {path}: {response.status_code}: {response.text}"
        )


def test_registration_and_authenticated_identity(client):
    response = client.get("/api/auth/me")
    assert response.status_code == 200
    student = response.json()
    assert student["student_id"] == 1
    assert student["college_name"] == "Test College"
    assert student["department"] == "Computer Science"
    assert student["course"] == "B.Tech"
    assert student["academic_year"] == "3rd Year"


def test_second_student_cannot_access_first_students_assessment(client):
    assessment_id = create_first_student_assessment(client)
    second = register_second_student(client)
    client.headers["Authorization"] = f"Bearer {second['access_token']}"

    assert client.get(f"/api/assessments/{assessment_id}").status_code == 404
    assert client.get("/api/users/1/assessments").status_code == 404


def test_second_student_cannot_access_or_end_first_students_session(client):
    assessment_id = create_first_student_assessment(client)
    created = client.post(
        "/api/sessions",
        json={"assessment_id": assessment_id, "track_name": "Test Track"},
    )
    assert created.status_code == 201
    session_id = created.json()["id"]

    second = register_second_student(client)
    client.headers["Authorization"] = f"Bearer {second['access_token']}"

    assert client.get(f"/api/sessions/{session_id}").status_code == 404
    assert client.patch(f"/api/sessions/{session_id}/end").status_code == 404


def test_second_student_cannot_read_or_submit_first_students_feedback(client):
    assessment_id = create_first_student_assessment(client)
    created = client.post(
        "/api/sessions",
        json={"assessment_id": assessment_id, "track_name": "Test Track"},
    )
    assert created.status_code == 201
    session_id = created.json()["id"]

    feedback = client.post(
        "/api/feedback",
        json={"session_id": session_id, "rating": 5, "mood_after": "calm"},
    )
    assert feedback.status_code == 201

    second = register_second_student(client)
    client.headers["Authorization"] = f"Bearer {second['access_token']}"

    assert client.get(
        f"/api/sessions/{session_id}/feedback"
    ).status_code == 404

    response = client.post(
        "/api/feedback",
        json={"session_id": session_id, "rating": 1},
    )
    assert response.status_code == 404

def test_login_returns_valid_access_token(client):
    response = client.post(
        "/api/auth/login",
        json={
            "email": "test.student@neurotune.test",
            "password": "TestPassword123!",
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["token_type"] == "bearer"
    assert result["access_token"]
    assert result["student"]["student_id"] == 1


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("course", "   "),
        ("academic_year", "   "),
    ],
)
def test_registration_rejects_blank_academic_details(client, field, value):
    payload = {
        "full_name": "Blank Field Student",
        "email": f"blank.{field}@neurotune.test",
        "password": "TestPassword123!",
        "college_name": "Test College",
        "department": "Computer Science",
        "course": "B.Tech",
        "academic_year": "3rd Year",
    }
    payload[field] = value

    response = client.post("/api/auth/register", json=payload)
    assert response.status_code == 422, response.text
from datetime import datetime, timedelta, timezone

import jwt

from backend.auth import JWT_ALGORITHM, JWT_SECRET_KEY


def test_jwt_without_exp_claim_is_rejected(client):
    token = jwt.encode(
        {"sub": "1"},
        JWT_SECRET_KEY,
        algorithm=JWT_ALGORITHM,
    )
    client.headers["Authorization"] = f"Bearer {token}"
    assert client.get("/api/auth/me").status_code == 401


def test_jwt_without_sub_claim_is_rejected(client):
    token = jwt.encode(
        {"exp": datetime.now(timezone.utc) + timedelta(minutes=5)},
        JWT_SECRET_KEY,
        algorithm=JWT_ALGORITHM,
    )
    client.headers["Authorization"] = f"Bearer {token}"
    assert client.get("/api/auth/me").status_code == 401


def test_registration_rejects_whitespace_only_password(client):
    response = client.post(
        "/api/auth/register",
        json={
            "full_name": "Whitespace Password",
            "email": "whitespace.password@neurotune.test",
            "password": "        ",
            "college_name": "Test College",
            "department": "Computer Science",
            "course": "B.Tech",
            "academic_year": "3rd Year",
        },
    )
    assert response.status_code == 422


def test_registration_validates_name_length_after_trimming(client):
    response = client.post(
        "/api/auth/register",
        json={
            "full_name": f" {'A' * 150} ",
            "email": "trimmed.name@neurotune.test",
            "password": "ValidPassword123!",
            "college_name": "Test College",
            "department": "Computer Science",
            "course": "B.Tech",
            "academic_year": "3rd Year",
        },
    )
    assert response.status_code == 201


def test_registration_rejects_name_over_limit_after_trimming(client):
    response = client.post(
        "/api/auth/register",
        json={
            "full_name": "A" * 151,
            "email": "long.name@neurotune.test",
            "password": "ValidPassword123!",
            "college_name": "Test College",
            "department": "Computer Science",
            "course": "B.Tech",
            "academic_year": "3rd Year",
        },
    )
    assert response.status_code == 422
