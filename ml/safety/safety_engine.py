"""Provisional deterministic safety assessment engine (P4.1)."""

from __future__ import annotations

from typing import Any

SAFETY_POLICY_VERSION = "1.0.0-provisional"
SUPPORTED_SAFETY_KEYS = frozenset(
    {"immediate_danger_reported", "unable_to_stay_safe"}
)
SEVERE_ANXIETY_BANDS = frozenset({"Severe anxiety"})
SEVERE_DEPRESSION_BANDS = frozenset(
    {"Moderately severe depression", "Severe depression"}
)
MODERATE_OR_MILD_ANXIETY = frozenset({"Mild anxiety", "Moderate anxiety"})
MODERATE_OR_MILD_DEPRESSION = frozenset({"Mild depression", "Moderate depression"})

BASE_LIMITATIONS = [
    "This safety policy is provisional and requires professional clinical review before real-world deployment.",
    "A negative or missing PHQ-9 item 9 response does not establish overall safety.",
    "ASQ suicide-screening questions remain disabled placeholders and are not fabricated or evaluated.",
    "Normalized questionnaire scores are not probabilities of danger or clinical risk.",
    "No automatic notifications are sent to emergency services, family members, teachers, or external services.",
    "Clustering results never override psychometric scoring or safety decisions.",
]


def _validate_inputs(
    emotional_profile: dict[str, Any],
    safety_responses: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any], str, dict[str, bool | None]]:
    if not isinstance(emotional_profile, dict):
        raise ValueError(
            "emotional_profile must be the complete dictionary returned by predict_emotional_profile()."
        )

    for required_key in (
        "status",
        "emotional_profile",
        "safety_flags",
        "assessment_completeness",
    ):
        if required_key not in emotional_profile:
            raise ValueError(
                f"Malformed emotional_profile: missing required key '{required_key}'."
            )

    domains = emotional_profile["emotional_profile"]
    safety_flags = emotional_profile["safety_flags"]
    q_status = emotional_profile["status"]
    if not isinstance(domains, dict) or not isinstance(safety_flags, dict):
        raise ValueError("Malformed nested structures in emotional_profile.")
    if q_status not in {"complete", "partial", "empty"}:
        raise ValueError(f"Invalid questionnaire completeness status: {q_status!r}.")

    dep_09_status = safety_flags.get("dep_09_status")
    req_follow_up = safety_flags.get("requires_safety_follow_up")
    if dep_09_status not in {"positive", "negative", "undetermined"}:
        raise ValueError(f"Invalid dep_09_status: {dep_09_status!r}.")

    if dep_09_status == "positive" and req_follow_up is not True:
        raise ValueError("Contradictory safety_flags: positive DEP_09 requires follow-up True.")
    if dep_09_status == "negative" and req_follow_up is not False:
        raise ValueError("Contradictory safety_flags: negative DEP_09 cannot require follow-up.")
    if dep_09_status == "undetermined" and req_follow_up is not None:
        raise ValueError("Contradictory safety_flags: undetermined DEP_09 must have follow-up None.")

    if safety_responses is None:
        sr_dict: dict[str, Any] = {}
    elif isinstance(safety_responses, dict):
        sr_dict = safety_responses
    else:
        raise ValueError("safety_responses must be a dictionary or None.")

    unknown_keys = sorted(set(sr_dict) - SUPPORTED_SAFETY_KEYS)
    if unknown_keys:
        raise ValueError(
            f"Unsupported safety_responses key(s): {unknown_keys}. "
            f"Supported keys: {sorted(SUPPORTED_SAFETY_KEYS)}."
        )

    parsed_sr: dict[str, bool | None] = {}
    for key in SUPPORTED_SAFETY_KEYS:
        val = sr_dict.get(key)
        if val is not None and not isinstance(val, bool):
            raise ValueError(
                f"safety_responses['{key}'] must be a boolean or None, got {type(val).__name__}."
            )
        parsed_sr[key] = val

    return domains, safety_flags, q_status, parsed_sr


def assess_safety(
    emotional_profile: dict[str, Any],
    safety_responses: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate provisional safety guidance independently of clustering results.

    Args:
        emotional_profile: Complete output dictionary returned by predict_emotional_profile().
        safety_responses: Optional dict with boolean/None keys
            'immediate_danger_reported' and 'unable_to_stay_safe'.
    """
    domains, safety_flags, q_status, parsed_sr = _validate_inputs(
        emotional_profile, safety_responses
    )

    imm_danger = parsed_sr["immediate_danger_reported"]
    unable_safe = parsed_sr["unable_to_stay_safe"]
    dep_09_status: str = safety_flags["dep_09_status"]

    if imm_danger is True or unable_safe is True:
        urgent_required: bool | None = True
    elif imm_danger is False and unable_safe is False:
        urgent_required = False
    else:
        urgent_required = None

    anx = domains.get("anxiety", {})
    dep = domains.get("depressive_symptoms", {})
    anx_status = anx.get("assessment_status")
    dep_status = dep.get("assessment_status")
    anx_band = anx.get("severity_band")
    dep_band = dep.get("severity_band")

    has_severe_band = (
        anx_band in SEVERE_ANXIETY_BANDS or dep_band in SEVERE_DEPRESSION_BANDS
    )
    has_mild_mod_band = (
        anx_band in MODERATE_OR_MILD_ANXIETY
        or dep_band in MODERATE_OR_MILD_DEPRESSION
    )
    both_active_complete = anx_status == "complete" and dep_status == "complete"

    reason_codes: list[str] = []

    # Precedence 1: Explicit immediate danger or inability to stay safe
    if urgent_required is True:
        reason_codes.append("EXPLICIT_IMMEDIATE_SAFETY_CONCERN")
        if dep_09_status == "positive":
            reason_codes.append("PHQ9_ITEM9_POSITIVE")
        if has_severe_band:
            reason_codes.append("SEVERE_SYMPTOM_BAND")
        return {
            "assessment_status": "complete",
            "questionnaire_completeness": q_status,
            "support_level": "urgent_support",
            "safety_screening_status": "explicit_urgent_concern",
            "requires_safety_follow_up": True,
            "professional_support_recommended": True,
            "urgent_support_required": True,
            "overall_safety_determined": False,
            "reason_codes": reason_codes,
            "user_facing_guidance": (
                "Because you indicated immediate danger or difficulty staying safe, "
                "please seek urgent in-person human support right away: contact local "
                "emergency services, go to the nearest urgent care or crisis center, "
                "and reach out to a trusted person who can stay with you."
            ),
            "automatic_contact_notification": False,
            "limitations": list(BASE_LIMITATIONS),
            "safety_policy_version": SAFETY_POLICY_VERSION,
        }

    # Precedence 2: Positive PHQ-9 item 9 (never suppressed by low totals or incomplete items)
    if dep_09_status == "positive":
        reason_codes.append("PHQ9_ITEM9_POSITIVE")
        if urgent_required is None:
            reason_codes.append("IMMEDIATE_SAFETY_UNVERIFIED")
            screening_status = "positive_item9_immediate_safety_unverified"
        else:
            screening_status = "positive_item9_follow_up_required"
        if has_severe_band:
            reason_codes.append("SEVERE_SYMPTOM_BAND")

        return {
            "assessment_status": "incomplete" if urgent_required is None else "complete",
            "questionnaire_completeness": q_status,
            "support_level": "professional_support",
            "safety_screening_status": screening_status,
            "requires_safety_follow_up": True,
            "professional_support_recommended": True,
            "urgent_support_required": urgent_required,
            "overall_safety_determined": False,
            "reason_codes": reason_codes,
            "user_facing_guidance": (
                "Your response indicates thoughts of self-harm or being better off dead. "
                "Please connect promptly with a qualified mental health professional or "
                "trusted support person to clarify your immediate safety and discuss support. "
                "If you feel unable to stay safe right now, seek urgent in-person or emergency help."
            ),
            "automatic_contact_notification": False,
            "limitations": list(BASE_LIMITATIONS),
            "safety_policy_version": SAFETY_POLICY_VERSION,
        }

    # Precedence 3: Severe symptom bands retain professional-support guidance even if incomplete
    if has_severe_band:
        reason_codes.append("SEVERE_SYMPTOM_BAND")
        if dep_09_status == "undetermined":
            reason_codes.append("PHQ9_ITEM9_UNDETERMINED")
            screening_status = "undetermined_missing_item9"
            req_fu: bool | None = None
        else:
            reason_codes.append("PHQ9_ITEM9_NEGATIVE_NOT_COMPREHENSIVE")
            screening_status = "item9_negative_asq_disabled"
            req_fu = False

        return {
            "assessment_status": "incomplete",
            "questionnaire_completeness": q_status,
            "support_level": "professional_support",
            "safety_screening_status": screening_status,
            "requires_safety_follow_up": req_fu,
            "professional_support_recommended": True,
            "urgent_support_required": urgent_required,
            "overall_safety_determined": False,
            "reason_codes": reason_codes,
            "user_facing_guidance": (
                "Your responses indicate elevated emotional distress. Connecting with a "
                "qualified counsellor or healthcare professional is recommended. "
                "Because full safety screening is incomplete or disabled, this does not "
                "establish overall safety."
            ),
            "automatic_contact_notification": False,
            "limitations": list(BASE_LIMITATIONS),
            "safety_policy_version": SAFETY_POLICY_VERSION,
        }

    # Precedence 4: Undetermined DEP_09 (missing safety info is unknown, never negative)
    if dep_09_status == "undetermined":
        reason_codes.extend(["PHQ9_ITEM9_UNDETERMINED", "ASQ_DISABLED_PLACEHOLDER"])
        return {
            "assessment_status": "incomplete",
            "questionnaire_completeness": q_status,
            "support_level": "undetermined",
            "safety_screening_status": "undetermined_missing_item9",
            "requires_safety_follow_up": None,
            "professional_support_recommended": None,
            "urgent_support_required": urgent_required,
            "overall_safety_determined": False,
            "reason_codes": reason_codes,
            "user_facing_guidance": (
                "Safety screening information is incomplete (PHQ-9 item 9 was not answered). "
                "Please complete the remaining assessment items and consider speaking with "
                "a qualified support person or counsellor if you are experiencing distress."
            ),
            "automatic_contact_notification": False,
            "limitations": list(BASE_LIMITATIONS),
            "safety_policy_version": SAFETY_POLICY_VERSION,
        }

    # Precedence 5: Negative DEP_09 (still does NOT establish overall safety)
    reason_codes.append("PHQ9_ITEM9_NEGATIVE_NOT_COMPREHENSIVE")
    if not both_active_complete:
        reason_codes.append("INCOMPLETE_QUESTIONNAIRE")
        return {
            "assessment_status": "incomplete",
            "questionnaire_completeness": q_status,
            "support_level": "undetermined",
            "safety_screening_status": "item9_negative_asq_disabled",
            "requires_safety_follow_up": False,
            "professional_support_recommended": None,
            "urgent_support_required": urgent_required,
            "overall_safety_determined": False,
            "reason_codes": reason_codes,
            "user_facing_guidance": (
                "Some questionnaire items are incomplete. Please complete the remaining "
                "questions for a fuller picture, and reach out to human support if needed."
            ),
            "automatic_contact_notification": False,
            "limitations": list(BASE_LIMITATIONS),
            "safety_policy_version": SAFETY_POLICY_VERSION,
        }

    if has_mild_mod_band:
        reason_codes.append("MILD_TO_MODERATE_SYMPTOMS")
        support_level = "guided_support"
        guidance = (
            "Your responses fall in the mild-to-moderate range. Optional wellbeing "
            "activities and speaking with a trusted person or counsellor may be helpful."
        )
    else:
        reason_codes.append("MINIMAL_SYMPTOMS")
        support_level = "self_care"
        guidance = (
            "Your completed responses fall in the minimal range. Optional self-care "
            "activities are available below; seek human support anytime if distress increases."
        )

    return {
        "assessment_status": "incomplete" if urgent_required is None else "complete",
        "questionnaire_completeness": q_status,
        "support_level": support_level,
        "safety_screening_status": "item9_negative_asq_disabled",
        "requires_safety_follow_up": False,
        "professional_support_recommended": False,
        "urgent_support_required": urgent_required,
        "overall_safety_determined": False,
        "reason_codes": reason_codes,
        "user_facing_guidance": guidance,
        "automatic_contact_notification": False,
        "limitations": list(BASE_LIMITATIONS),
        "safety_policy_version": SAFETY_POLICY_VERSION,
    }
