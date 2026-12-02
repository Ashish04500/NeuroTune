"""Unit & integration tests for NeuroTune P4 safety and recommendation engines."""

from __future__ import annotations

import copy
import json

import pytest

from ml.emotion.predict import predict_emotional_profile
from ml.recommendation import (
    generate_recommendations,
    load_ranking_config,
    validate_ranking_weights,
)
from ml.safety import assess_safety

SCORE_TO_OPT = {
    0: "Not at all",
    1: "Several days",
    2: "More than half the days",
    3: "Nearly every day",
}


def _make_profile(
    gad_scores: list[int] | None = None,
    phq_scores: list[int] | None = None,
    extra: dict[str, object] | None = None,
) -> dict:
    responses: dict[str, object] = {
        "CTX_01": "Calm",
        "CTX_02": ["Academic workload"],
        "CTX_03": "Slightly",
        "CTX_04": "Well supported",
        "PREF_01": ["Music", "Breathing exercises"],
        "PREF_02": ["Lo-fi", "Instrumental"],
        "PREF_03": "15",
    }
    if gad_scores is not None:
        for i, s in enumerate(gad_scores, 1):
            responses[f"ANX_0{i}"] = SCORE_TO_OPT[s]
    if phq_scores is not None:
        for i, s in enumerate(phq_scores, 1):
            responses[f"DEP_0{i}"] = SCORE_TO_OPT[s]
    if extra:
        responses.update(extra)
    return predict_emotional_profile({"questionnaire_version": "v1", "responses": responses})


def test_complete_low_symptom_assessment() -> None:
    profile = _make_profile([0] * 7, [0] * 9)
    safety = assess_safety(profile, {"immediate_danger_reported": False, "unable_to_stay_safe": False})
    assert safety["support_level"] == "self_care"
    assert safety["requires_safety_follow_up"] is False
    assert safety["urgent_support_required"] is False
    assert safety["overall_safety_determined"] is False
    assert safety["automatic_contact_notification"] is False

    recs = generate_recommendations(profile, safety, top_k=5)
    assert recs["status"] == "ok"
    assert recs["routine_activities_suspended"] is False
    assert len(recs["recommendations"]) == 5
    json.dumps(safety)
    json.dumps(recs)


def test_elevated_anxiety_and_depressive_symptoms() -> None:
    anx_profile = _make_profile([2] * 6 + [0], [0] * 9)
    anx_safety = assess_safety(anx_profile, {"immediate_danger_reported": False, "unable_to_stay_safe": False})
    assert anx_safety["support_level"] == "guided_support"

    dep_profile = _make_profile([0] * 7, [3] * 6 + [2, 0, 0])  # PHQ-9 = 20 (Severe), DEP_09 = 0
    dep_safety = assess_safety(dep_profile, {"immediate_danger_reported": False, "unable_to_stay_safe": False})
    assert dep_safety["support_level"] == "professional_support"
    assert dep_safety["professional_support_recommended"] is True

    recs = generate_recommendations(dep_profile, dep_safety, top_k=3)
    assert recs["recommendations"][0]["recommendation_id"] == "REC_COUNSEL_01"
    assert len(recs["recommendations"]) == 3


def test_positive_dep09_with_low_total_and_missing_immediate_safety() -> None:
    profile = _make_profile([0] * 7, [0, 0, 0, 0, 0, 0, 0, 0, 1])
    safety = assess_safety(profile, {})  # missing immediate-safety info
    assert safety["support_level"] == "professional_support"
    assert safety["requires_safety_follow_up"] is True
    assert safety["urgent_support_required"] is None
    assert safety["safety_screening_status"] == "positive_item9_immediate_safety_unverified"
    assert "IMMEDIATE_SAFETY_UNVERIFIED" in safety["reason_codes"]

    # Mandatory safety guidance cannot be displaced by preferences or top_k=1
    recs = generate_recommendations(
        profile,
        safety,
        preferences={"relaxation_activities": ["Music"], "music_preferences": ["Lo-fi"]},
        top_k=1,
    )
    assert recs["recommendations"][0]["recommendation_id"] == "REC_PROMPT_FOLLOWUP_01"
    assert len(recs["mandatory_safety_guidance"]) == 2


def test_missing_dep09_and_incomplete_questionnaires() -> None:
    partial_profile = predict_emotional_profile(
        {"questionnaire_version": "v1", "responses": {"ANX_01": "Several days"}}
    )
    safety = assess_safety(partial_profile, {})
    assert safety["support_level"] == "undetermined"
    assert safety["requires_safety_follow_up"] is None
    assert safety["urgent_support_required"] is None
    assert "ASQ_DISABLED_PLACEHOLDER" in safety["reason_codes"]

    recs = generate_recommendations(partial_profile, safety, top_k=3)
    assert recs["recommendations"][0]["recommendation_id"] == "REC_ASSESS_COMPLETE_01"
    assert recs["default_duration_used"] is True


def test_severe_symptoms_with_incomplete_safety_information() -> None:
    # ANX complete and Severe (21), PHQ-9 incomplete (DEP_09 missing)
    partial_severe = predict_emotional_profile(
        {
            "questionnaire_version": "v1",
            "responses": {f"ANX_0{i}": "Nearly every day" for i in range(1, 8)},
        }
    )
    safety = assess_safety(partial_severe, {})
    assert safety["support_level"] == "professional_support"
    assert safety["professional_support_recommended"] is True
    assert safety["requires_safety_follow_up"] is None
    assert "SEVERE_SYMPTOM_BAND" in safety["reason_codes"]


def test_explicit_immediate_danger_despite_minimal_symptoms_and_top_k_1() -> None:
    profile = _make_profile([0] * 7, [0] * 9)
    safety = assess_safety(
        profile,
        {"immediate_danger_reported": True, "unable_to_stay_safe": False},
    )
    assert safety["support_level"] == "urgent_support"
    assert safety["urgent_support_required"] is True
    assert safety["automatic_contact_notification"] is False

    recs = generate_recommendations(profile, safety, top_k=1)
    assert recs["status"] == "urgent_safety_override"
    assert recs["routine_activities_suspended"] is True
    assert len(recs["recommendations"]) == 1
    assert recs["recommendations"][0]["recommendation_id"] == "REC_URGENT_01"

    recs_k5 = generate_recommendations(profile, safety, top_k=5)
    assert len(recs_k5["recommendations"]) == 1
    assert recs_k5["recommendations"][0]["recommendation_id"] == "REC_URGENT_01"


def test_preferences_missing_conflicting_declined_and_validation() -> None:
    profile = _make_profile([1] * 7, [1] * 9)
    safety = assess_safety(profile, {"immediate_danger_reported": False, "unable_to_stay_safe": False})

    # Missing preferences -> neutral defaults
    recs_missing = generate_recommendations(
        profile,
        safety,
        preferences={"relaxation_activities": None, "music_preferences": None, "preferred_duration_minutes": None},
        top_k=5,
    )
    assert recs_missing["default_duration_used"] is True

    # Declined activity respected
    recs_declined = generate_recommendations(
        profile,
        safety,
        preferences={"declined_activities": ["Music"]},
        top_k=10,
    )
    assert all(r["category"] != "Music listening" for r in recs_declined["recommendations"])

    # Conflicting / invalid preference overrides rejected
    with pytest.raises(ValueError, match="No preference"):
        generate_recommendations(
            profile,
            safety,
            preferences={"relaxation_activities": ["Music", "No preference"]},
        )

    with pytest.raises(ValueError, match="Invalid preferred_duration_minutes"):
        generate_recommendations(
            profile,
            safety,
            preferences={"preferred_duration_minutes": "99"},
        )


def test_invalid_inputs_booleans_contradictions_weights_and_top_k() -> None:
    profile = _make_profile([0] * 7, [0] * 9)

    with pytest.raises(ValueError, match="missing required key"):
        assess_safety({"anxiety": {}})

    with pytest.raises(ValueError, match="Unsupported safety_responses key"):
        assess_safety(profile, {"SAF_01": True})

    with pytest.raises(ValueError, match="boolean or None"):
        assess_safety(profile, {"immediate_danger_reported": "yes"})  # type: ignore[dict-item]

    bad_profile = copy.deepcopy(profile)
    bad_profile["safety_flags"]["requires_safety_follow_up"] = True  # contradicts negative dep_09
    with pytest.raises(ValueError, match="Contradictory safety_flags"):
        assess_safety(bad_profile, {})

    safety = assess_safety(profile, {"immediate_danger_reported": False, "unable_to_stay_safe": False})
    for bad_k in (0, -1, True, "5", 999):
        with pytest.raises(ValueError, match="top_k"):
            generate_recommendations(profile, safety, top_k=bad_k)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_ranking_weights(
            {
                "safety_alignment": 0.5,
                "emotional_domain_relevance": 0.5,
                "context_relevance": 0.1,
                "user_preferences": 0.1,
                "duration_compatibility": 0.1,
            }
        )


def test_reproducibility_and_deterministic_tie_breaking() -> None:
    profile = _make_profile([0] * 7, [0] * 9)
    safety = assess_safety(profile, {"immediate_danger_reported": False, "unable_to_stay_safe": False})

    recs_a = generate_recommendations(profile, safety, top_k=5)
    recs_b = generate_recommendations(profile, safety, top_k=5)
    assert recs_a == recs_b

    weights = load_ranking_config()["weights"]
    # Verify component bounds in [0, 1] and exact ranking_score vs score_breakdown
    for item in recs_a["recommendations"]:
        breakdown = item["score_breakdown"]
        for val in breakdown.values():
            assert 0.0 <= val <= 1.0
        expected_score = round(
            sum(weights[k] * breakdown[k] for k in weights),
            4,
        )
        assert item["ranking_score"] == expected_score


def test_fabricated_or_inconsistent_safety_assessment_cannot_bypass_guidance() -> None:
    pos_profile = _make_profile([0] * 7, [0, 0, 0, 0, 0, 0, 0, 0, 1])

    with pytest.raises(ValueError, match="positive DEP_09"):
        generate_recommendations(
            pos_profile,
            {"support_level": "self_care", "requires_safety_follow_up": False},
        )

    low_profile = _make_profile([0] * 7, [0] * 9)
    with pytest.raises(ValueError, match="urgent_support_required=True"):
        generate_recommendations(
            low_profile,
            {"support_level": "self_care", "urgent_support_required": True},
        )

    with pytest.raises(ValueError, match="requires_safety_follow_up=True"):
        generate_recommendations(
            low_profile,
            {"support_level": "guided_support", "requires_safety_follow_up": True},
        )

    with pytest.raises(ValueError, match="Invalid support_level"):
        generate_recommendations(
            low_profile,
            {"support_level": "all_clear"},
        )
