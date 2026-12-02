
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

    # Do not enter the TestClient context manager here:
    # the application's startup lifespan would initialize
    # the real project database.
    test_client = TestClient(app)

    yield test_client

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "database": "connected",
    }


def test_create_assessment(client):
    payload = {
        "user_id": "test_user",
        "reported_mood": "stressed",
        "mood_intensity": 7,
        "emotional_goal": "relaxation",
    }

    response = client.post("/api/assessments", json=payload)

    assert response.status_code == 201

    data = response.json()

    assert data["id"] > 0
    assert data["user_id"] == "test_user"
    assert data["reported_mood"] == "stressed"
    assert data["mood_intensity"] == 7
    assert data["emotional_goal"] == "relaxation"
    assert data["predicted_emotion"] is None


def test_get_assessment_by_id(client):
    payload = {
        "user_id": "test_user",
        "reported_mood": "happy",
        "mood_intensity": 5,
    }

    created = client.post("/api/assessments", json=payload)
    assessment_id = created.json()["id"]

    response = client.get(f"/api/assessments/{assessment_id}")

    assert response.status_code == 200
    assert response.json()["id"] == assessment_id
    assert response.json()["reported_mood"] == "happy"


def test_get_nonexistent_assessment(client):
    response = client.get("/api/assessments/99999")

    assert response.status_code == 404
    assert response.json()["detail"] == "Assessment not found."


def test_get_user_assessments(client):
    payload = {
        "user_id": "user_123",
        "reported_mood": "calm",
        "mood_intensity": 4,
    }

    client.post("/api/assessments", json=payload)

    response = client.get("/api/users/user_123/assessments")

    assert response.status_code == 200
    assert len(response.json()) == 1
    assert response.json()[0]["user_id"] == "user_123"


def test_invalid_mood_intensity(client):
    payload = {
        "user_id": "test_user",
        "reported_mood": "stressed",
        "mood_intensity": 15,
    }

    response = client.post("/api/assessments", json=payload)

    assert response.status_code == 422


def test_empty_user_id_is_rejected(client):
    payload = {
        "user_id": "   ",
        "reported_mood": "stressed",
        "mood_intensity": 5,
    }

    response = client.post("/api/assessments", json=payload)

    assert response.status_code == 400
    assert response.json()["detail"] == "User ID cannot be empty."
