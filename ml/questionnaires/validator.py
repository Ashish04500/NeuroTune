"""Validation, scoring, and independent safety flag checks for NeuroTune."""

from __future__ import annotations

from typing import Any

from jsonschema import Draft202012Validator

from ml.questionnaires.loader import (
    get_question_map,
    load_questionnaire,
    load_schema,
    load_scoring_config,
)

DEFAULT_EXCLUSIVE_OPTIONS = frozenset(
    {"None", "No preference", "Prefer not to answer"}
)


def validate_questionnaire_schema(
    questionnaire: dict[str, Any] | None = None,
    schema: dict[str, Any] | None = None,
) -> None:
    """Validate questionnaire JSON against Draft 2020-12 schema and structural invariants."""
    q_doc = questionnaire if questionnaire is not None else load_questionnaire()
    s_doc = schema if schema is not None else load_schema()

    Draft202012Validator.check_schema(s_doc)
    validator = Draft202012Validator(s_doc)
    validator.validate(q_doc)

    questions = q_doc["questions"]
    get_question_map(questions)

    for question in questions:
        qid = question["question_id"]
        options = question["options"]
        score_mapping = question["score_mapping"]
        exclusive = question.get("mutually_exclusive_options", [])

        if len(options) != len(set(options)):
            raise ValueError(f"Duplicate options found in {qid}.")

        for opt in exclusive:
            if opt not in options:
                raise ValueError(
                    f"Mutually exclusive option '{opt}' not in options for {qid}."
                )

        if score_mapping is not None:
            for opt in score_mapping:
                if opt not in options:
                    raise ValueError(
                        f"score_mapping key '{opt}' not in options for {qid}."
                    )

        if question["implementation_status"] == "active" and not options:
            raise ValueError(f"Active question {qid} must define options.")


def _exclusive_options_for(question: dict[str, Any]) -> set[str]:
    configured = set(question.get("mutually_exclusive_options", []))
    return configured | (DEFAULT_EXCLUSIVE_OPTIONS & set(question["options"]))


def validate_response_item(
    question: dict[str, Any],
    response: Any,
) -> dict[str, Any]:
    """Validate a single response against its question metadata."""
    qid = question["question_id"]

    if question["implementation_status"] != "active":
        if response is not None:
            raise ValueError(
                f"Cannot accept response for disabled placeholder question {qid}."
            )
        return {
            "question_id": qid,
            "status": "disabled_placeholder",
            "value": None,
            "numeric_score": None,
        }

    if response is None:
        return {
            "question_id": qid,
            "status": "missing",
            "value": None,
            "numeric_score": None,
        }

    options = question["options"]
    response_type = question["response_type"]
    score_mapping = question["score_mapping"]

    if response_type == "multi_select":
        if not isinstance(response, list) or not response:
            raise ValueError(
                f"Multi-select response for {qid} must be a non-empty list."
            )
        if any(not isinstance(item, str) for item in response):
            raise ValueError(
                f"Multi-select response items for {qid} must be strings."
            )
        if len(response) != len(set(response)):
            raise ValueError(
                f"Duplicate selections are not allowed for {qid}."
            )
        invalid = [item for item in response if item not in options]
        if invalid:
            raise ValueError(
                f"Invalid option(s) {invalid} for {qid}."
            )
        exclusive = _exclusive_options_for(question)
        selected_exclusive = [item for item in response if item in exclusive]
        if selected_exclusive and len(response) > 1:
            raise ValueError(
                f"Mutually exclusive option(s) {selected_exclusive} cannot be "
                f"combined with other selections for {qid}."
            )
        return {
            "question_id": qid,
            "status": "answered",
            "value": list(response),
            "numeric_score": None,
        }

    if not isinstance(response, str) or response not in options:
        raise ValueError(
            f"Invalid response '{response}' for {qid}. Expected one of {options}."
        )

    numeric_score = (
        score_mapping[response] if score_mapping is not None else None
    )
    return {
        "question_id": qid,
        "status": "answered",
        "value": response,
        "numeric_score": numeric_score,
    }


def validate_responses(
    responses: dict[str, Any],
    questionnaire: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate a full response payload without computing emotional profiles."""
    if not isinstance(responses, dict):
        raise ValueError("Responses payload must be a dictionary.")

    q_doc = questionnaire if questionnaire is not None else load_questionnaire()
    question_map = get_question_map(q_doc["questions"])

    unknown_ids = sorted(set(responses) - set(question_map))
    if unknown_ids:
        raise ValueError(f"Unknown question_id(s) in responses: {unknown_ids}")

    items: dict[str, dict[str, Any]] = {}
    missing_ids: list[str] = []
    answered_ids: list[str] = []
    disabled_ids: list[str] = []

    for qid, question in question_map.items():
        raw_value = responses.get(qid)
        item_result = validate_response_item(question, raw_value)
        items[qid] = item_result
        if item_result["status"] == "missing":
            missing_ids.append(qid)
        elif item_result["status"] == "answered":
            answered_ids.append(qid)
        else:
            disabled_ids.append(qid)

    return {
        "valid": True,
        "items": items,
        "answered_question_ids": answered_ids,
        "missing_question_ids": missing_ids,
        "disabled_question_ids": disabled_ids,
    }


def _resolve_severity_band(
    total_score: int | float,
    bands: list[dict[str, Any]] | None,
) -> str | None:
    if not bands:
        return None
    for band in bands:
        if band["min"] <= total_score <= band["max"]:
            return band["label"]
    raise ValueError(f"Total score {total_score} outside configured bands.")


def score_instrument(
    instrument_name: str,
    responses: dict[str, Any],
    questionnaire: dict[str, Any] | None = None,
    scoring_config: dict[str, Any] | None = None,
    *,
    allow_disabled_synthetic: bool = False,
) -> dict[str, Any]:
    """Score a single clinical instrument from validated or synthetic responses.

    Missing responses are never treated as zero; incomplete instruments return
    status='incomplete' with total_score=None.
    """
    q_doc = questionnaire if questionnaire is not None else load_questionnaire()
    s_cfg = scoring_config if scoring_config is not None else load_scoring_config()

    instruments = s_cfg["instruments"]
    if instrument_name not in instruments:
        raise ValueError(f"Unknown instrument: {instrument_name}")

    cfg = instruments[instrument_name]
    if not cfg.get("contributes_to_clinical_severity", False):
        raise ValueError(
            f"Instrument '{instrument_name}' does not contribute to clinical severity."
        )

    if cfg["implementation_status"] != "active" and not allow_disabled_synthetic:
        raise ValueError(
            f"Instrument '{instrument_name}' is disabled ({cfg['implementation_status']})."
        )

    if instrument_name.startswith("PROMIS"):
        raise ValueError(
            f"Instrument '{instrument_name}' has reserved scoring tables only."
        )

    question_map = get_question_map(q_doc["questions"])
    item_ids: list[str] = cfg["item_ids"]
    reverse_ids = set(cfg.get("reverse_scored_items", []))
    min_item, max_item = cfg["item_range"]

    missing_items: list[str] = []
    item_scores: dict[str, int | float] = {}

    for qid in item_ids:
        raw_val = responses.get(qid)
        if raw_val is None:
            missing_items.append(qid)
            continue

        question = question_map[qid]
        if question["implementation_status"] == "active":
            validated = validate_response_item(question, raw_val)
            raw_score = validated["numeric_score"]
        else:
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                raise ValueError(
                    f"Synthetic score for disabled item {qid} must be numeric."
                )
            if not (min_item <= raw_val <= max_item):
                raise ValueError(
                    f"Synthetic score {raw_val} for {qid} outside [{min_item}, {max_item}]."
                )
            raw_score = raw_val

        final_score = (max_item - raw_score) if qid in reverse_ids else raw_score
        item_scores[qid] = final_score

    if missing_items:
        return {
            "instrument": instrument_name,
            "status": "incomplete",
            "total_score": None,
            "severity_band": None,
            "missing_items": missing_items,
            "item_scores": item_scores,
        }

    total_score = sum(item_scores.values())
    severity_band = _resolve_severity_band(total_score, cfg.get("severity_bands"))
    return {
        "instrument": instrument_name,
        "status": "complete",
        "total_score": total_score,
        "severity_band": severity_band,
        "missing_items": [],
        "item_scores": item_scores,
    }


def evaluate_safety_flags(
    responses: dict[str, Any],
    questionnaire: dict[str, Any] | None = None,
    scoring_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate independent safety screening flags without automated notifications."""
    q_doc = questionnaire if questionnaire is not None else load_questionnaire()
    s_cfg = scoring_config if scoring_config is not None else load_scoring_config()
    question_map = get_question_map(q_doc["questions"])

    phq9_trigger = s_cfg["instruments"]["PHQ-9"]["safety_trigger"]
    dep9_id = phq9_trigger["question_id"]
    dep9_question = question_map[dep9_id]
    dep9_raw = responses.get(dep9_id)
    dep9_validated = validate_response_item(dep9_question, dep9_raw)

    if dep9_validated["status"] == "missing":
        dep9_status = "undetermined"
        requires_follow_up: bool | None = None
    else:
        score = dep9_validated["numeric_score"]
        if score >= phq9_trigger["trigger_min_score"]:
            dep9_status = "positive"
            requires_follow_up = True
        else:
            dep9_status = "negative"
            requires_follow_up = False

    asq_ids = s_cfg["instruments"]["ASQ candidate"]["item_ids"]
    for saf_id in asq_ids:
        if responses.get(saf_id) is not None:
            raise ValueError(
                f"Cannot accept response for disabled safety placeholder {saf_id}."
            )

    return {
        "dep_09_status": dep9_status,
        "requires_safety_follow_up": requires_follow_up,
        "overall_safety_determined": False,
        "safety_note": (
            "A negative or missing PHQ-9 item 9 response does not establish "
            "overall safety; comprehensive safety screening (ASQ) remains "
            "disabled/unverified."
        ),
        "asq_status": "disabled_placeholder",
        "automated_emergency_notifications": False,
    }
