import pandas as pd
from fastapi.testclient import TestClient

from backend.database.db import get_db
from backend.database.models import CompletedAssessment
from backend.main import app
from ml.music_emotion import curated_catalog


def _complete_assessment(client, assessment_data, safety_responses=None):
    payload = {
        "assessment_data": assessment_data,
        "safety_responses": safety_responses,
        "top_k": 5,
    }
    resp = client.post("/api/assessments/complete", json=payload)
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_unauthenticated_and_nonexistent_assessment(isolated_test_client):
    unauth_client = TestClient(app)
    resp_unauth = unauth_client.post(
        "/api/assessments/completed/1/music-recommendations",
        json={"target_valence": 0.2, "target_arousal": -0.2},
    )
    assert resp_unauth.status_code in (401, 403)

    resp_missing = isolated_test_client.post(
        "/api/assessments/completed/999999/music-recommendations",
        json={"target_valence": 0.2, "target_arousal": -0.2},
    )
    assert resp_missing.status_code == 404


def test_other_student_cannot_access_assessment(isolated_test_client, assessment_data):
    created = _complete_assessment(isolated_test_client, assessment_data)
    assessment_id = created["assessment_id"]

    other_client = TestClient(app)
    reg = other_client.post(
        "/api/auth/register",
        json={
            "full_name": "Other Student",
            "email": "other.student@neurotune.test",
            "password": "OtherPassword123!",
            "college_name": "Test College",
            "department": "Computer Science",
            "course": "B.Tech",
            "academic_year": "3rd Year",
        },
    )
    assert reg.status_code == 201, reg.text
    other_client.headers.update({"Authorization": f"Bearer {reg.json()['access_token']}"})

    resp = other_client.post(
        f"/api/assessments/completed/{assessment_id}/music-recommendations",
        json={"target_valence": 0.0, "target_arousal": 0.0},
    )
    assert resp.status_code == 404


def test_missing_explicit_permission_fails_closed(isolated_test_client, assessment_data):
    created = _complete_assessment(
        isolated_test_client,
        assessment_data,
        safety_responses={"immediate_danger_reported": False, "unable_to_stay_safe": False},
    )
    assessment_id = created["assessment_id"]

    resp = isolated_test_client.post(
        f"/api/assessments/completed/{assessment_id}/music-recommendations",
        json={"target_valence": 0.2, "target_arousal": -0.3},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["assessment_id"] == assessment_id
    assert body["status"] == "safety_suspended"
    assert body["music_recommendations_allowed"] is False
    assert body["support_level"] == "self_care"
    assert body["recommendations"] == []


def test_urgent_support_fails_closed_and_preserves_guidance(
    isolated_test_client, assessment_data
):
    created = _complete_assessment(
        isolated_test_client,
        assessment_data,
        safety_responses={"immediate_danger_reported": True, "unable_to_stay_safe": False},
    )
    assessment_id = created["assessment_id"]

    resp = isolated_test_client.post(
        f"/api/assessments/completed/{assessment_id}/music-recommendations",
        json={"target_valence": 0.1, "target_arousal": -0.1},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "safety_suspended"
    assert body["support_level"] == "urgent_support"
    assert body["music_recommendations_allowed"] is False
    assert body["recommendations"] == []
    assert len(body["mandatory_safety_guidance"]) >= 1


def test_client_cannot_inject_safety_or_paths(isolated_test_client, assessment_data):
    created = _complete_assessment(isolated_test_client, assessment_data)
    assessment_id = created["assessment_id"]

    resp_extra = isolated_test_client.post(
        f"/api/assessments/completed/{assessment_id}/music-recommendations",
        json={
            "target_valence": 0.1,
            "target_arousal": -0.1,
            "music_recommendations_allowed": True,
        },
    )
    assert resp_extra.status_code == 422

    resp_weights = isolated_test_client.post(
        f"/api/assessments/completed/{assessment_id}/music-recommendations",
        json={
            "target_valence": 0.1,
            "target_arousal": -0.1,
            "valence_weight": 0.8,
            "arousal_weight": 0.8,
        },
    )
    assert resp_weights.status_code == 422


def test_routine_suspension_blocks_even_if_permission_true(
    isolated_test_client, assessment_data
):
    created = _complete_assessment(isolated_test_client, assessment_data)
    assessment_id = created["assessment_id"]

    db_gen = app.dependency_overrides[get_db]()
    db = next(db_gen)
    try:
        record = db.get(CompletedAssessment, assessment_id)
        safety = dict(record.safety_assessment)
        safety["music_recommendations_allowed"] = True
        rec_res = dict(record.recommendation_result)
        rec_res["routine_activities_suspended"] = True
        record.safety_assessment = safety
        record.recommendation_result = rec_res
        db.commit()
    finally:
        db_gen.close()

    resp = isolated_test_client.post(
        f"/api/assessments/completed/{assessment_id}/music-recommendations",
        json={"target_valence": 0.1, "target_arousal": -0.1},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "safety_suspended"
    assert body["music_recommendations_allowed"] is False
    assert body["recommendations"] == []


def test_permitted_assessment_with_synthetic_catalog_and_no_path_leak(
    isolated_test_client, assessment_data, tmp_path, monkeypatch
):
    created = _complete_assessment(
        isolated_test_client,
        assessment_data,
        safety_responses={"immediate_danger_reported": False, "unable_to_stay_safe": False},
    )
    assessment_id = created["assessment_id"]

    db_gen = app.dependency_overrides[get_db]()
    db = next(db_gen)
    try:
        record = db.get(CompletedAssessment, assessment_id)
        safety = dict(record.safety_assessment)
        safety["music_recommendations_allowed"] = True
        record.safety_assessment = safety
        db.commit()
    finally:
        db_gen.close()

    # Without catalog/audio config -> 503 with no local path leaked
    resp_503 = isolated_test_client.post(
        f"/api/assessments/completed/{assessment_id}/music-recommendations",
        json={"target_valence": 0.2, "target_arousal": -0.3},
    )
    assert resp_503.status_code == 503
    assert "C:\\" not in resp_503.text and "/" not in resp_503.json()["detail"]

    # With synthetic catalog + audio dir
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    (audio_dir / "t1.mp3").write_bytes(b"ID3")
    (audio_dir / "t2.mp3").write_bytes(b"ID3")

    cat_path = tmp_path / "curated_music_catalog.csv"
    pd.DataFrame(
        [
            {
                "track_id": 1,
                "title": "Calm Breeze",
                "artist": "A1",
                "predicted_valence": 0.25,
                "predicted_arousal": -0.35,
                "license_name": "CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "source_url": "https://example.com/1",
                "attribution_text": "Calm Breeze by A1",
                "duration_seconds": 120.0,
                "audio_filename": "t1.mp3",
                "is_available": True,
            },
            {
                "track_id": 2,
                "title": "High Energy",
                "artist": "A2",
                "predicted_valence": 0.8,
                "predicted_arousal": 0.9,
                "license_name": "CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "source_url": "https://example.com/2",
                "attribution_text": "High Energy by A2",
                "duration_seconds": 95.0,
                "audio_filename": "t2.mp3",
                "is_available": True,
            },
        ]
    ).to_csv(cat_path, index=False)

    monkeypatch.setattr(curated_catalog, "DEFAULT_CURATED_CATALOG_PATH", cat_path)
    monkeypatch.setenv("NEUROTUNE_AUDIO_DIR", str(audio_dir))

    resp_ok = isolated_test_client.post(
        f"/api/assessments/completed/{assessment_id}/music-recommendations",
        json={
            "target_valence": 0.2,
            "target_arousal": -0.3,
            "mode": "match",
            "top_n": 2,
            "valence_weight": 0.5,
            "arousal_weight": 0.5,
            "diversity_strength": 0.0,
        },
    )
    assert resp_ok.status_code == 200, resp_ok.text
    body = resp_ok.json()
    assert body["status"] == "ok"
    assert body["music_recommendations_allowed"] is True
    assert len(body["recommendations"]) == 2
    assert body["recommendations"][0]["track_id"] == "1"
    assert body["recommendations"][0]["title"] == "Calm Breeze"
    assert body["recommendations"][0]["playback_url"] == "/api/music/tracks/1/audio"
    assert "audio_path" not in body["recommendations"][0]
    assert str(tmp_path) not in resp_ok.text
