from backend.services import assessment_workflow_service as workflow


def test_cluster_runs_after_safety_and_recommendations(monkeypatch):
    events = []
    original_profile = {
        "status": "complete",
        "preferences": {"music": True},
    }
    safety_result = {"support_level": "professional_support"}
    recommendation_result = {"status": "ok"}
    cluster_result = {
        "status": "complete",
        "cluster_id": 2,
        "is_exploratory": True,
    }

    def fake_emotion(data):
        events.append("emotion")
        return original_profile.copy()

    def fake_safety(emotional_profile, safety_responses):
        events.append("safety")
        assert "ml_cluster_profile" not in emotional_profile
        return safety_result

    def fake_recommendations(
        emotional_profile,
        safety_assessment,
        preferences,
        top_k,
    ):
        events.append("recommendations")
        assert "ml_cluster_profile" not in emotional_profile
        assert safety_assessment is safety_result
        return recommendation_result

    def fake_cluster(data):
        events.append("cluster")
        return cluster_result

    monkeypatch.setattr(workflow, "predict_emotional_profile", fake_emotion)
    monkeypatch.setattr(workflow, "assess_safety", fake_safety)
    monkeypatch.setattr(workflow, "generate_recommendations", fake_recommendations)
    monkeypatch.setattr(workflow, "predict_cluster_profile", fake_cluster)

    result = workflow.run_assessment_workflow(
        {"questionnaire_version": "v1", "responses": {}}
    )

    assert events == [
        "emotion",
        "safety",
        "recommendations",
        "cluster",
    ]
    assert result["emotional_profile"]["ml_cluster_profile"] == cluster_result
    assert result["safety_assessment"] is safety_result
    assert result["recommendation_result"] is recommendation_result



def test_cluster_failure_does_not_block_assessment(monkeypatch):
    safety_result = {"support_level": "professional_support"}
    recommendation_result = {"status": "ok"}

    monkeypatch.setattr(
        workflow,
        "predict_emotional_profile",
        lambda data: {"status": "complete", "preferences": {}},
    )
    monkeypatch.setattr(
        workflow,
        "assess_safety",
        lambda emotional_profile, safety_responses: safety_result,
    )
    monkeypatch.setattr(
        workflow,
        "generate_recommendations",
        lambda **kwargs: recommendation_result,
    )

    def fail_cluster(data):
        raise FileNotFoundError("Test-only missing model")

    monkeypatch.setattr(workflow, "predict_cluster_profile", fail_cluster)

    result = workflow.run_assessment_workflow(
        {"questionnaire_version": "v1", "responses": {}}
    )

    assert result["emotional_profile"]["ml_cluster_profile"]["status"] == "unavailable"
    assert result["safety_assessment"] is safety_result
    assert result["recommendation_result"] is recommendation_result
