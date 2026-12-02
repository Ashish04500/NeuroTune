"""Unit tests for NeuroTune Phase 1 questionnaire module."""

from __future__ import annotations

import copy

import pytest
from jsonschema import ValidationError

from ml.questionnaires import (
    evaluate_safety_flags,
    get_question_map,
    load_master_csv,
    load_questionnaire,
    load_questions,
    load_schema,
    load_scoring_config,
    score_instrument,
    validate_questionnaire_schema,
    validate_responses,
)


def _complete_gad7_responses(option: str = "Several days") -> dict[str, str]:
    return {f"ANX_0{i}": option for i in range(1, 8)}


def _complete_phq9_responses(option: str = "Not at all") -> dict[str, str]:
    return {f"DEP_0{i}": option for i in range(1, 10)}


def test_unique_question_ids_and_counts() -> None:
    q_doc = load_questionnaire()
    questions = q_doc["questions"]
    ids = [q["question_id"] for q in questions]
    assert len(ids) == len(set(ids))
    assert len(questions) == 46

    active = load_questions(active_only=True)
    disabled = [
        q for q in questions if q["implementation_status"] == "disabled_placeholder"
    ]
    assert len(active) == 23
    assert len(disabled) == 23

    q_map = get_question_map(questions)
    assert len(q_map) == 46

    with pytest.raises(ValueError, match="Duplicate question_id"):
        get_question_map(questions + [questions[0]])


def test_json_schema_draft_2020_12_validation() -> None:
    schema = load_schema()
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    validate_questionnaire_schema()

    broken = copy.deepcopy(load_questionnaire())
    del broken["questions"][0]["permission_status"]
    with pytest.raises(ValidationError):
        validate_questionnaire_schema(broken, schema)


def test_json_and_csv_consistency() -> None:
    json_questions = load_questionnaire()["questions"]
    csv_questions = load_master_csv()
    assert len(json_questions) == len(csv_questions)

    for j_item, c_item in zip(json_questions, csv_questions, strict=True):
        normalized_j = copy.deepcopy(j_item)
        normalized_j.setdefault("mutually_exclusive_options", [])
        assert normalized_j == c_item


def test_valid_responses_and_numerical_encoding() -> None:
    payload = {
        **_complete_gad7_responses("Several days"),
        **_complete_phq9_responses("More than half the days"),
        "CTX_01": "Calm",
        "CTX_02": ["Academic workload", "Career uncertainty"],
        "CTX_03": "Moderately",
        "CTX_04": "Well supported",
        "PREF_01": ["Music", "Breathing exercises"],
        "PREF_02": ["Lo-fi", "Instrumental"],
        "PREF_03": "15",
    }
    result = validate_responses(payload)
    assert result["valid"] is True
    assert result["items"]["ANX_01"]["numeric_score"] == 1
    assert result["items"]["DEP_01"]["numeric_score"] == 2
    assert result["items"]["CTX_01"]["numeric_score"] is None
    assert result["items"]["PREF_03"]["numeric_score"] is None

    gad7 = score_instrument("GAD-7", payload)
    assert gad7["status"] == "complete"
    assert gad7["total_score"] == 7
    assert gad7["severity_band"] == "Mild anxiety"

    phq9 = score_instrument("PHQ-9", payload)
    assert phq9["status"] == "complete"
    assert phq9["total_score"] == 18
    assert phq9["severity_band"] == "Moderately severe depression"


def test_reverse_scoring_configuration_and_synthetic_pss10() -> None:
    scoring_cfg = load_scoring_config()
    pss_cfg = scoring_cfg["instruments"]["PSS-10"]
    assert pss_cfg["reverse_scored_items"] == [
        "STR_04",
        "STR_05",
        "STR_07",
        "STR_08",
    ]
    assert pss_cfg["severity_bands"] is None

    q_map = get_question_map(load_questionnaire()["questions"])
    for qid in pss_cfg["item_ids"]:
        expected_reverse = qid in pss_cfg["reverse_scored_items"]
        assert q_map[qid]["reverse_scoring"] is expected_reverse

    # Synthetic PSS-10 scoring: all raw=1 -> 6 normal items (1) + 4 reversed (4-1=3) = 18
    synthetic_pss = {f"STR_{i:02d}": 1 for i in range(1, 11)}
    pss_result = score_instrument(
        "PSS-10",
        synthetic_pss,
        allow_disabled_synthetic=True,
    )
    assert pss_result["status"] == "complete"
    assert pss_result["total_score"] == 18
    assert pss_result["severity_band"] is None
    assert pss_result["item_scores"]["STR_04"] == 3
    assert pss_result["item_scores"]["STR_01"] == 1


def test_missing_responses_never_zero_and_incomplete_not_scored() -> None:
    partial_gad7 = {
        "ANX_01": "Not at all",
        "ANX_02": "Several days",
    }
    validated = validate_responses(partial_gad7)
    assert validated["items"]["ANX_03"]["status"] == "missing"
    assert validated["items"]["ANX_03"]["numeric_score"] is None
    assert "ANX_03" in validated["missing_question_ids"]

    gad7_score = score_instrument("GAD-7", partial_gad7)
    assert gad7_score["status"] == "incomplete"
    assert gad7_score["total_score"] is None
    assert gad7_score["severity_band"] is None
    assert len(gad7_score["missing_items"]) == 5


def test_invalid_responses_and_mutually_exclusive_options() -> None:
    with pytest.raises(ValueError, match="Unknown question_id"):
        validate_responses({"UNKNOWN_01": "Yes"})

    with pytest.raises(ValueError, match="Invalid response"):
        validate_responses({"ANX_01": "Always"})

    with pytest.raises(ValueError, match="Duplicate selections"):
        validate_responses({"PREF_01": ["Music", "Music"]})

    with pytest.raises(ValueError, match="Mutually exclusive"):
        validate_responses({"CTX_02": ["Academic workload", "None"]})

    with pytest.raises(ValueError, match="Mutually exclusive"):
        validate_responses({"CTX_02": ["Other", "Prefer not to answer"]})

    with pytest.raises(ValueError, match="Mutually exclusive"):
        validate_responses({"PREF_01": ["Yoga", "No preference"]})

    with pytest.raises(ValueError, match="Mutually exclusive"):
        validate_responses({"PREF_02": ["Lo-fi", "No preference"]})

    # Single mutually exclusive selection is valid
    valid_exclusive = validate_responses(
        {
            "CTX_02": ["Prefer not to answer"],
            "PREF_01": ["No preference"],
            "PREF_02": ["No preference"],
        }
    )
    assert valid_exclusive["valid"] is True


def test_disabled_instruments_and_non_clinical_exclusion() -> None:
    for disabled_id in ("STR_01", "FAT_01", "SLP_01", "SAF_01"):
        with pytest.raises(ValueError, match="disabled"):
            validate_responses({disabled_id: "Not at all"})

    for disabled_inst in (
        "PSS-10",
        "PROMIS Fatigue 4a",
        "PROMIS Sleep Disturbance 4a",
    ):
        with pytest.raises(ValueError, match="disabled"):
            score_instrument(disabled_inst, {})

    with pytest.raises(ValueError, match="does not contribute to clinical severity"):
        score_instrument("Custom", {"CTX_01": "Happy"})

    with pytest.raises(ValueError, match="does not contribute to clinical severity"):
        score_instrument("ASQ candidate", {})


def test_safety_flag_preservation_and_independent_evaluation() -> None:
    q_map = get_question_map(load_questionnaire()["questions"])
    assert q_map["DEP_09"]["safety_flag"] is True
    for i in range(1, 6):
        assert q_map[f"SAF_0{i}"]["safety_flag"] is True

    # Positive item 9 -> independent follow-up True
    pos = evaluate_safety_flags({"DEP_09": "Several days"})
    assert pos["dep_09_status"] == "positive"
    assert pos["requires_safety_follow_up"] is True
    assert pos["overall_safety_determined"] is False
    assert pos["automated_emergency_notifications"] is False

    # Zero item 9 -> negative for item 9, but NOT proof of overall safety
    neg = evaluate_safety_flags({"DEP_09": "Not at all"})
    assert neg["dep_09_status"] == "negative"
    assert neg["requires_safety_follow_up"] is False
    assert neg["overall_safety_determined"] is False
    assert neg["automated_emergency_notifications"] is False

    # Missing item 9 -> undetermined
    missing = evaluate_safety_flags({})
    assert missing["dep_09_status"] == "undetermined"
    assert missing["requires_safety_follow_up"] is None
    assert missing["overall_safety_determined"] is False
    assert missing["asq_status"] == "disabled_placeholder"
    assert missing["automated_emergency_notifications"] is False
