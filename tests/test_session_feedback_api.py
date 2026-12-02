import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.database.db import Base, get_db
from backend.database import models
from backend.main import app


@pytest.fixture
def client():
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    TestingSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        expire_on_commit=False,
    )

    Base.metadata.create_all(bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    # Avoid running the application lifespan against the real database.
    test_client = TestClient(app)

    yield test_client

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


@pytest.fixture
def assessment_id(client):
    response = client.post(
        "/api/assessments",
        json={
            "user_id": "test_user",
            "reported_mood": "stressed",
            "mood_intensity": 7,
            "emotional_goal": "relaxation",
        },
    )

    assert response.status_code == 201

    return response.json()["id"]


@pytest.fixture
def session_id(client, assessment_id):
    response = client.post(
        "/api/sessions",
        json={
            "assessment_id": assessment_id,
            "track_name": "Relaxing Piano",
            "artist_name": "Demo Artist",
            "duration_seconds": 240,
        },
    )

    assert response.status_code == 201

    return response.json()["id"]


def test_create_music_session(client, assessment_id):
    response = client.post(
        "/api/sessions",
        json={
            "assessment_id": assessment_id,
            "track_name": "Relaxing Piano",
            "artist_name": "Demo Artist",
            "duration_seconds": 240,
        },
    )

    assert response.status_code == 201

    data = response.json()

    assert data["assessment_id"] == assessment_id
    assert data["track_name"] == "Relaxing Piano"
    assert data["artist_name"] == "Demo Artist"
    assert data["duration_seconds"] == 240
    assert data["started_at"] is not None
    assert data["ended_at"] is None


def test_create_session_with_nonexistent_assessment(client):
    response = client.post(
        "/api/sessions",
        json={
            "assessment_id": 999,
            "track_name": "Relaxing Piano",
        },
    )

    assert response.status_code == 400


def test_get_music_session(client, session_id):
    response = client.get(f"/api/sessions/{session_id}")

    assert response.status_code == 200
    assert response.json()["id"] == session_id


def test_get_nonexistent_music_session(client):
    response = client.get("/api/sessions/999")

    assert response.status_code == 404


def test_end_music_session(client, session_id):
    response = client.patch(
        f"/api/sessions/{session_id}/end"
    )

    assert response.status_code == 200
    assert response.json()["id"] == session_id
    assert response.json()["ended_at"] is not None


def test_end_music_session_twice(client, session_id):
    first_response = client.patch(
        f"/api/sessions/{session_id}/end"
    )

    second_response = client.patch(
        f"/api/sessions/{session_id}/end"
    )

    assert first_response.status_code == 200
    assert second_response.status_code == 400


def test_submit_feedback(client, session_id):
    response = client.post(
        "/api/feedback",
        json={
            "session_id": session_id,
            "rating": 5,
            "mood_after": "calm",
            "comments": "I feel more relaxed.",
        },
    )

    assert response.status_code == 201

    data = response.json()

    assert data["session_id"] == session_id
    assert data["rating"] == 5
    assert data["mood_after"] == "calm"
    assert data["comments"] == "I feel more relaxed."
    assert data["created_at"] is not None


def test_submit_feedback_with_invalid_rating(client, session_id):
    response = client.post(
        "/api/feedback",
        json={
            "session_id": session_id,
            "rating": 8,
        },
    )

    assert response.status_code == 422


def test_submit_feedback_for_nonexistent_session(client):
    response = client.post(
        "/api/feedback",
        json={
            "session_id": 999,
            "rating": 4,
        },
    )

    assert response.status_code == 404


def test_duplicate_feedback_is_rejected(client, session_id):
    payload = {
        "session_id": session_id,
        "rating": 5,
        "mood_after": "calm",
    }

    first_response = client.post(
        "/api/feedback",
        json=payload,
    )

    second_response = client.post(
        "/api/feedback",
        json=payload,
    )

    assert first_response.status_code == 201
    assert second_response.status_code == 400


def test_get_session_feedback(client, session_id):
    client.post(
        "/api/feedback",
        json={
            "session_id": session_id,
            "rating": 4,
            "mood_after": "better",
        },
    )

    response = client.get(
        f"/api/sessions/{session_id}/feedback"
    )

    assert response.status_code == 200
    assert response.json()["session_id"] == session_id
    assert response.json()["rating"] == 4


def test_get_feedback_when_none_exists(client, session_id):
    response = client.get(
        f"/api/sessions/{session_id}/feedback"
    )

    assert response.status_code == 404


def test_get_feedback_for_nonexistent_session(client):
    response = client.get(
        "/api/sessions/999/feedback"
    )

    assert response.status_code == 404
